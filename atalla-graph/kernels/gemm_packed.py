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

``ATALLA_GEMM_SUM=compensated`` changes the arithmetic of the single-row,
several-K-tile case (one decoded token through a Linear layer): each tile is
added with an error-free two-sum, the rounding errors are summed in a second
register and folded in once at the end. A long BF16 running sum otherwise
loses every tile's low bits once the total is large. It costs six lane ops a
tile and is no longer bit-identical to the compiled kernel. Other shapes keep
the running sum.
"""

from __future__ import annotations

import math
import os

from .common import TILE, sdma_ctl_val
from .packer import ISSUE_GAP, _Gen, assemble, row_regs, weight_row


def _build(M: int, N: int, K: int, A: int, W: int, C: int, c_zero: bool, far: frozenset) -> _Gen:
    ks = int(math.ceil(max(K, 1) / TILE) * TILE)
    kt = ks // TILE
    tk = min(TILE, K)
    g = _Gen()
    ones = g.const(-1)
    g.emit(f"mv_stm m1, {ones}")
    # A single-row A leaves SP0 half empty, so each weight tile is split: its
    # first rows go to SP1 and the rest to the top half of SP0. The two DMAs run
    # side by side, which halves the wait for a tile.
    split_ok = M == 1 and kt > 1
    comp = split_ok and os.environ.get("ATALLA_GEMM_SUM", "").strip().lower() == "compensated"
    row = row_regs(g, TILE if split_ok else max(min(M, TILE), min(N, TILE)))
    wsplit = [0]  # rows of the current weight tile that live in SP1 (0: all of them)

    def wsrc(r: int, n: int) -> tuple:
        wr = weight_row(r, n)
        if wsplit[0] and wr >= wsplit[0]:
            return 0, row(TILE // 2 + wr - wsplit[0])
        return 1, row(wr)

    sdma_ld, sdma_st, vld, vst = g.sdma_ld, g.sdma_st, g.vld, g.vst

    GL, GG, GA = ISSUE_GAP["load"], ISSUE_GAP["gemm"], ISSUE_GAP["lane"]

    def push(n: int, first: int = 0, last: int | None = None, pool: tuple = (1, 30)) -> None:
        """Load weight rows ``first..last-1`` and push them into the array in order.

        Each push sits ``GL`` loads behind its own load, so it never waits for
        it. When the tile is split over both scratchpads the loads alternate
        between them (two a packet), and rows wait in registers for their turn."""
        last = n if last is None else last
        regs = list(pool) if isinstance(pool, list) else [f"v{i}" for i in range(pool[0], pool[1] + 1)]
        t = g.stream()
        order = list(range(first, last))
        if wsplit[0]:
            q1 = [r for r in order if wsrc(r, n)[0] == 1]
            q0 = [r for r in order if wsrc(r, n)[0] == 0]
            queues = [q for q in (q1, q0) if q]
        else:
            queues = [order]
        gap = max(1, min(GL, len(regs) - 2)) * len(queues)
        free, held, when = list(regs), {}, {}
        emitted, nxt, turn = [], first, 0

        def lw(q: int) -> None:
            i = min(len(emitted) - 1, when[q] + gap)
            g.emit(f"lw_vi v0, {held[q]}, 0, m0", writes=("sys",), reads=(f"{t}{emitted[i]}",))
            free.append(held.pop(q))

        while nxt < last:
            left = [q for q in queues if q]
            ready = nxt in held and (not left or len(emitted) - when[nxt] > gap or not free)
            if ready:
                lw(nxt)
                nxt += 1
                continue
            # Keep one register for the row the next push needs.
            want = next(q for q in left if nxt in q) if nxt not in held else None
            if want is not None and len(free) <= 1:
                q = want
            else:
                q = left[turn % len(left)]
                turn += 1
            r = q.pop(0) if q is not want or q[0] == nxt or len(free) > 1 else q.pop(q.index(nxt))
            held[r] = free.pop(0)
            when[r] = len(emitted)
            vld(held[r], *wsrc(r, n), tk, tok=f"{t}{r}")
            emitted.append(r)

    def rows(m: int, a_pad: int, a_cols: int, c_pad: int | None, out_pad: int | None, n: int,
             acc: list | None = None) -> None:
        """``m`` rows of load A, gemm, add, store, each stage placed behind the
        previous one by its issue gap. ``c_pad`` is where the running C row is
        read from (None adds zero); with ``acc`` the sum stays in registers."""
        t = g.stream()
        if acc is not None:
            pa = min(GL + 2, 4)
            pr = 12 - pa
            va = lambda r: f"v{1 + r % pa}"
            vr = lambda r: f"v{1 + pa + r % pr}"
            gg = max(0, min(GG, pr - 2))
        else:
            pa, pc = GL + 2, GL + 2
            pr = 30 - pa - pc
            va = lambda r: f"v{1 + r % pa}"
            vc = lambda r: f"v{1 + pa + r % pc}"
            vr = lambda r: f"v{1 + pa + pc + r % pr}"
            gg = max(0, min(GG, pr - GA - 2))
        ga_ = pa - 2
        end = m - 1

        def stage(i: int) -> None:
            if 0 <= i < m:
                vld(va(i), a_pad, row(i), a_cols, tok=f"{t}a{i}")
            j = i - ga_
            if 0 <= j < m:
                g.emit(f"gemm_vv {vr(j)}, {va(j)}, v0, m1", reads=("sys", f"{t}a{min(end, j + ga_)}"),
                       writes=(f"{t}g{j}",))
            k = j - gg
            if acc is not None:
                if 0 <= k < m:
                    g.emit(f"add_vv {acc[k]}, {vr(k)}, {acc[k]}, m1", reads=(f"{t}g{min(end, k + gg)}",))
                return
            kc = k + ga_
            if c_pad is not None and 0 <= kc < m:
                vld(vc(kc), c_pad, row(kc), n, tok=f"{t}c{kc}")
            if 0 <= k < m:
                rd = (f"{t}g{min(end, k + gg)}",) + ((f"{t}c{min(end, k + ga_)}",) if c_pad is not None else ())
                g.emit(f"add_vv {vr(k)}, {vr(k)}, {vc(k) if c_pad is not None else 'v0'}, m1",
                       reads=rd, writes=(f"{t}s{k}",))
            q = k - GA
            if 0 <= q < m:
                vst(vr(q), out_pad, row(q), n, after=f"{t}s{min(end, q + GA)}")

        for i in range(m + ga_ + gg + GA + 1):
            stage(i)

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
                rows(m, 0, tk, None if c_zero else 1, 1, n)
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
                    wsplit[0] = (n + 1) // 2 if n > 1 else 0
                    grp = max(d for d in range(1, min(kt, TILE // 2 if wsplit[0] else TILE) + 1) if kt % d == 0)
                    if wsplit[0]:
                        ctl_w = g.const(sdma_ctl_val(1, wsplit[0], tk, ks))
                        ctl_w0 = g.const(sdma_ctl_val(0, n - wsplit[0], tk, ks))
                        x_top = g.const(64 * (TILE // 2))
                        xw2 = g.reg()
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
                    if comp:
                        g.emit("add_vv v31, v0, v0, m1")
                else:
                    sdma_ld(1, xcn, ctl_c)
                    for r in range(m):
                        vld(acc[r], 1, row(r), n)
                    if comp:
                        g.emit("add_vv v31, v0, v0, m1")
                g.emit(f"add_s {xw}, {xwn}, x0")
                if m == 1 and wsplit[0]:
                    g.emit(f"add_s {xw2}, {xwn}, {g.const(wsplit[0] * ks * 2)}")

                if m == 1:
                    def start() -> None:
                        sdma_ld(1, xw, ctl_w)
                        g.emit(f"addi_s {xw}, {xw}, 64")
                        if wsplit[0]:
                            sdma_ld(0, xw2, ctl_w0, base=x_top)
                            g.emit(f"addi_s {xw2}, {xw2}, 64")
                        push(n, 0, n - 1, pool=[f"v{i}" for i in (*range(2, 5), *range(6, 13), *range(14, 25 if comp else 29),
                                                               *(() if comp else (30,)))])
                        v = "v29"
                        vld(v, *wsrc(n - 1, n), tk)
                        vld("v1", 0, f"{xrow}, x0", tk)
                        g.emit(f"addi_s {xrow}, {xrow}, 64")

                    def finish() -> None:
                        g.emit("lw_vi v0, v29, 0, m0", writes=("sys",))
                        gemm("v5", "v1")
                        if not comp:
                            g.emit(f"add_vv {acc[0]}, v5, {acc[0]}, m1")
                            return
                        # s = acc + x exactly as (s, err); v31 collects err.
                        a, x = acc[0], "v5"
                        g.emit(f"add_vv v25, {a}, {x}, m1")       # s
                        g.emit(f"sub_vv v26, v25, {a}, m1")       # x' = s - acc
                        g.emit("sub_vv v27, v25, v26, m1")        # acc' = s - x'
                        g.emit(f"sub_vv v27, {a}, v27, m1")       # acc - acc'
                        g.emit(f"sub_vv v28, {x}, v26, m1")       # x - x'
                        g.emit("add_vv v27, v27, v28, m1")        # err
                        g.emit("add_vv v31, v31, v27, m1")
                        g.emit(f"add_vv {a}, v25, v0, m1")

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
                    push(n, pool=(1, 12))
                    sdma_ld(0, xa, ctl_a)
                    g.emit(f"addi_s {xa}, {xa}, 64")
                    rows(m, 0, TILE, None, None, n, acc=acc)
                    g.loop_end(xk, ones, top_k, far_loop(top_k))
                if comp:
                    g.emit(f"add_vv {acc[0]}, {acc[0]}, v31, m1")
                for r in range(m):
                    vst(acc[r], 1, row(r), n)
                sdma_st(1, xcn, ctl_c)
                wsplit[0] = 0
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
                    rows(m, 1, TILE, 0 if with_c else None, 0, n)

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
