"""Hand-packed tiled GEMM kernel (``ATALLA_GEMM_SCHEDULE=packed``).

Same DRAM layout and the same arithmetic as the AtallaC kernel in ``gemm.py``
(``C += bf16(A_tile @ W_tile)`` per K step), but written directly as assembly
and packed into VLIW packets here instead of going through the C compiler and
``build_compiler.schedule_program``.

What it does differently:

- Every value lives in a register; there is no stack frame and no spill.
- Tile addresses, DMA control words and row indices are constants or simple
  increments computed once, not recomputed from the config table every loop.
- Row loops are straight-line code, so one packet carries several rows' ops.
- The weight tile is pushed once per (N tile, K tile) and reused across M
  tiles when K fits in one tile.
- A single-row A (M == 1) is loaded once as a (K tiles x 32) block and the
  output row accumulates in a vector register across the K sweep.

Packing rules are in ``packer.py``.
"""

from __future__ import annotations

import math

from .common import TILE, sdma_ctl_val
from .packer import _Gen, assemble, row_regs, weight_row


def _build(M: int, N: int, K: int, A: int, W: int, C: int, c_zero: bool, far: frozenset) -> _Gen:
    ks = int(math.ceil(max(K, 1) / TILE) * TILE)
    kt = ks // TILE
    tk = min(TILE, K)
    g = _Gen()
    ones = g.const(-1)
    g.emit(f"mv_stm m1, {ones}")
    row = row_regs(g, max(min(M, TILE), min(N, TILE)))

    sdma_ld, sdma_st, vld, vst = g.sdma_ld, g.sdma_st, g.vld, g.vst

    def push(n: int, first: int = 0, last: int | None = None) -> None:
        """Load weight rows ``first..last-1`` from SP1 and push them into the array."""
        for r in range(first, n if last is None else last):
            v = f"v{29 + r % 3}"
            vld(v, 1, row(weight_row(r, n)), tk)
            g.emit(f"lw_vi v0, {v}, 0, m0", writes=("sys",))

    def gemm(dst: str, src: str) -> None:
        g.emit(f"gemm_vv {dst}, {src}, v0, m1", reads=("sys",))

    def far_loop(name: str) -> bool:
        return name in far

    m_parts = ([(TILE, M // TILE, 0)] if M >= TILE else []) + ([(M % TILE, 1, M // TILE)] if M % TILE else [])
    n_parts = ([(TILE, N // TILE, 0)] if N >= TILE else []) + ([(N % TILE, 1, N // TILE)] if N % TILE else [])
    s_k = g.const(64 * ks)      # bytes from one 32-row A or W tile to the next
    s_c = g.const(64 * N)       # bytes from one 32-row C tile to the next
    work = list(g.free)

    for pi, (m, mt, m0) in enumerate(m_parts):
        for qi, (n, nt, n0) in enumerate(n_parts):
            g.free = list(work)
            tag = f"r{pi}{qi}"
            a_base = A + m0 * TILE * ks * 2
            w_base = W + n0 * TILE * ks * 2
            c_base = C + (m0 * TILE * N + n0 * TILE) * 2
            ctl_w = g.const(sdma_ctl_val(1, n, tk, ks))
            xwn = g.const(w_base)
            xcn = g.const(c_base)
            xn = g.const(-nt) if nt > 1 else None

            if kt == 1:
                # One K tile: push the weight tile once per N tile, sweep M tiles.
                ctl_a = g.const(sdma_ctl_val(0, m, tk, ks))
                ctl_c = g.const(sdma_ctl_val(1, m, n, N))
                xa0 = g.const(a_base)
                if mt == 1:
                    sdma_ld(0, xa0, ctl_a)
                else:
                    xa, xc, xm = g.reg(), g.reg(), g.reg()
                top_n = g.label(f"{tag}_n") if nt > 1 else None
                sdma_ld(1, xwn, ctl_w)
                push(n)
                if mt > 1:
                    g.emit(f"add_s {xa}, {xa0}, x0")
                    g.emit(f"add_s {xc}, {xcn}, x0")
                    g.const(-mt, xm)
                    top_m = g.label(f"{tag}_m")
                    sdma_ld(0, xa, ctl_a)
                c_addr = xc if mt > 1 else xcn
                if not c_zero:
                    sdma_ld(1, c_addr, ctl_c)
                for r in range(m):
                    va, vr, vc = f"v{1 + r % 6}", f"v{7 + r % 6}", f"v{13 + r % 6}"
                    if c_zero:
                        # Three mask-port uses per row: two rows fit in three packets.
                        ph = [(3, 0), (3, 1), (3, 2), (3, 0)] if r % 2 == 0 else [(3, 1), (3, 2), (3, 1), (3, 2)]
                        g.vld(va, 0, row(r), tk, phase=ph[0])
                        g.emit(f"gemm_vv {vr}, {va}, v0, m1", reads=("sys",), phase=ph[1])
                        g.emit(f"add_vv {vr}, {vr}, v0, m1", phase=ph[2])
                        g.vst(vr, 1, row(r), n, phase=ph[3])
                        continue
                    vld(va, 0, row(r), tk)
                    vld(vc, 1, row(r), n)
                    gemm(vr, va)
                    g.emit(f"add_vv {vr}, {vr}, {vc}, m1")
                    vst(vr, 1, row(r), n)
                sdma_st(1, c_addr, ctl_c)
                if mt > 1:
                    g.emit(f"add_s {xa}, {xa}, {s_k}")
                    g.emit(f"add_s {xc}, {xc}, {s_c}")
                    g.loop_end(xm, ones, top_m, far_loop(top_m))
                if nt > 1:
                    g.emit(f"add_s {xwn}, {xwn}, {s_k}")
                    g.emit(f"addi_s {xcn}, {xcn}, 64")
                    g.loop_end(xn, ones, top_n, far_loop(top_n))
                continue

            xw = g.reg()
            if m <= 16:
                # Several K tiles, short M tile: C rows accumulate in v13..v28.
                assert mt == 1
                acc = [f"v{13 + r}" for r in range(m)]
                ctl_c = g.const(sdma_ctl_val(1, m, n, N))
                if m == 1:
                    # View the single A row as (K tiles x 32) and keep a block of it in SP0.
                    grp = max(d for d in range(1, min(kt, TILE) + 1) if kt % d == 0)
                    windows = kt // grp
                    ctl_a = g.const(sdma_ctl_val(0, grp, TILE, TILE))
                    xa0 = g.const(a_base)
                    xrow = g.reg()
                    xk = g.reg() if grp > 1 else None
                    if windows == 1:
                        sdma_ld(0, xa0, ctl_a)
                    else:
                        xa, xkw = g.reg(), g.reg()
                        s_win = g.const(64 * grp)
                else:
                    ctl_a = g.const(sdma_ctl_val(0, m, TILE, ks))
                    xa0 = g.const(a_base)
                    xa, xk = g.reg(), g.reg()
                top_n = g.label(f"{tag}_n") if nt > 1 else None
                if c_zero:
                    for r in range(m):
                        g.emit(f"add_vv {acc[r]}, v0, v0, m1")
                else:
                    sdma_ld(1, xcn, ctl_c)
                    for r in range(m):
                        vld(acc[r], 1, row(r), n)
                g.emit(f"add_s {xw}, {xwn}, x0")

                if m == 1:
                    def start() -> None:
                        sdma_ld(1, xw, ctl_w)
                        g.emit(f"addi_s {xw}, {xw}, 64")
                        push(n, 0, n - 1)
                        v = f"v{29 + (n - 1) % 3}"
                        vld(v, 1, row(weight_row(n - 1, n)), tk)
                        vld("v1", 0, f"{xrow}, x0", tk)
                        g.emit(f"addi_s {xrow}, {xrow}, 64")

                    def finish() -> None:
                        g.emit(f"lw_vi v0, v{29 + (n - 1) % 3}, 0, m0", writes=("sys",))
                        gemm("v5", "v1")
                        g.emit(f"add_vv {acc[0]}, v5, {acc[0]}, m1")

                    if windows > 1:
                        g.emit(f"add_s {xa}, {xa0}, x0")
                        g.const(-windows, xkw)
                        top_w = g.label(f"{tag}_w")
                        sdma_ld(0, xa, ctl_a)
                    g.emit(f"addi_s {xrow}, x0, 0")
                    start()
                    if grp > 1:
                        g.const(-(grp - 1), xk)
                        top_k = g.label(f"{tag}_k")
                        finish()
                        start()
                        g.loop_end(xk, ones, top_k, far_loop(top_k))
                    finish()
                    if windows > 1:
                        g.emit(f"add_s {xa}, {xa}, {s_win}")
                        g.loop_end(xkw, ones, top_w, far_loop(top_w))
                else:
                    g.emit(f"add_s {xa}, {xa0}, x0")
                    g.const(-kt, xk)
                    top_k = g.label(f"{tag}_k")
                    sdma_ld(1, xw, ctl_w)
                    g.emit(f"addi_s {xw}, {xw}, 64")
                    push(n)
                    sdma_ld(0, xa, ctl_a)
                    g.emit(f"addi_s {xa}, {xa}, 64")
                    for r in range(m):
                        va, vr = f"v{1 + r % 4}", f"v{5 + r % 4}"
                        vld(va, 0, row(r), TILE)
                        gemm(vr, va)
                        g.emit(f"add_vv {acc[r]}, {vr}, {acc[r]}, m1")
                    g.loop_end(xk, ones, top_k, far_loop(top_k))
                for r in range(m):
                    vst(acc[r], 1, row(r), n)
                sdma_st(1, xcn, ctl_c)
            else:
                # Several K tiles, tall M tile: C stays in SP0 for the K sweep,
                # W then A stream through SP1.
                ctl_a = g.const(sdma_ctl_val(1, m, TILE, ks))
                ctl_c = g.const(sdma_ctl_val(0, m, n, N))
                xa0 = g.const(a_base)
                xam, xa, xc, xk = g.reg(), g.reg(), g.reg(), g.reg()
                xm = g.reg() if mt > 1 else None
                g.emit(f"add_s {xam}, {xa0}, x0")
                top_n = g.label(f"{tag}_n") if nt > 1 else None
                g.emit(f"add_s {xc}, {xcn}, x0")
                if mt > 1:
                    g.emit(f"add_s {xam}, {xa0}, x0")
                    g.const(-mt, xm)
                    top_m = g.label(f"{tag}_m")
                g.emit(f"add_s {xw}, {xwn}, x0")
                g.emit(f"add_s {xa}, {xam}, x0")
                if not c_zero:
                    sdma_ld(0, xc, ctl_c)

                def body(with_c: bool) -> None:
                    sdma_ld(1, xw, ctl_w)
                    g.emit(f"addi_s {xw}, {xw}, 64")
                    push(n)
                    sdma_ld(1, xa, ctl_a)
                    g.emit(f"addi_s {xa}, {xa}, 64")
                    for r in range(m):
                        va, vr, vc = f"v{1 + r % 6}", f"v{7 + r % 6}", f"v{13 + r % 6}"
                        vld(va, 1, row(r), TILE)
                        if with_c:
                            vld(vc, 0, row(r), n)
                        gemm(vr, va)
                        g.emit(f"add_vv {vr}, {vr}, {vc if with_c else 'v0'}, m1")
                        vst(vr, 0, row(r), n)

                rest = kt
                if c_zero:
                    body(False)
                    rest = kt - 1
                g.const(-rest, xk)
                top_k = g.label(f"{tag}_k")
                body(True)
                g.loop_end(xk, ones, top_k, far_loop(top_k))
                sdma_st(0, xc, ctl_c)
                if mt > 1:
                    g.emit(f"add_s {xam}, {xam}, {s_k}")
                    g.emit(f"add_s {xc}, {xc}, {s_c}")
                    g.loop_end(xm, ones, top_m, far_loop(top_m))
            if nt > 1:
                g.emit(f"add_s {xwn}, {xwn}, {s_k}")
                g.emit(f"addi_s {xcn}, {xcn}, 64")
                g.loop_end(xn, ones, top_n, far_loop(top_n))
    g.blocks[-1].tail = "halt"
    return g


def gemm_packed_asm(M: int, N: int, K: int, A_GMEM: int, W_GMEM: int, C_GMEM: int,
                    *, c_zero: bool = True) -> tuple[str, dict]:
    """Return packetized assembly for ``build_compiler.compile_prepacked_asm``.

    ``c_zero`` says the output buffer starts as zeros (no bias preloaded), which
    lets the kernel skip loading it.
    """
    return assemble(lambda far: _build(M, N, K, A_GMEM, W_GMEM, C_GMEM, c_zero, far))
