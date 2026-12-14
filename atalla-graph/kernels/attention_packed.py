"""Hand-packed fused attention for N = D = 32 (``ATALLA_PACKED_KERNELS=sdpa``).

Same DRAM layout and per-row arithmetic as ``flash_sdpa_n32d32.c``:

    s = bf16(q @ K^T) * scale;  p = softmax(s);  o = bf16(p @ V)

The compiled kernel reloads and pushes the K tile and the V tile for every
query row (64 weight pushes per row). Here K is pushed once, all 32 rows get
their scores and softmax, the probabilities wait in SP0, then V is pushed once
and all 32 rows get their output. Weight tiles go through SP1, whose DMA load
resets the weight counter, so no warm-up pushes are needed. The ``rsum``
result makes the same BF16 round trip through DRAM as in ``softmax_packed.py``
(``SCR``, 128 free bytes). Packing rules are in ``packer.py``.
"""

from __future__ import annotations

import struct

from .common import TILE, sdma_ctl_val
from .packer import _Gen, assemble, row_regs, weight_row


def _build(scale: float, Q: int, K: int, V: int, O: int, SCR: int, far: frozenset) -> _Gen:
    n = TILE
    g = _Gen()
    row = row_regs(g, n)
    x_scale = g.const(struct.unpack("<I", struct.pack("<f", scale))[0])
    c_one = g.const(0x3F80)
    scr = [g.const(SCR), g.const(SCR + 64)]
    ctl0 = g.const(sdma_ctl_val(0, n, n, n))
    ctl1 = g.const(sdma_ctl_val(1, n, n, n))
    xq, xk, xv, xo = g.const(Q), g.const(K), g.const(V), g.const(O)
    temps = list(g.free)

    def push(addr: str) -> None:
        g.sdma_ld(1, addr, ctl1, also_writes=("sys",))
        for r in range(n):
            v = f"v{16 + r % 16}"
            g.vld(v, 1, row(weight_row(r, n)), n)
            g.emit(f"lw_vi v0, {v}, 0, m0", writes=("sys",))

    push(xk)
    g.sdma_ld(0, xq, ctl0)
    for k in range(n):
        v, vm, vq = f"v{1 + k % 16}", f"v{17 + k % 8}", f"v{25 + k % 6}"
        x, tok = temps[k % len(temps)], f"scr{k % 2}"
        g.vld(v, 0, row(k), n)
        g.emit(f"gemm_vv {v}, {v}, v0, m0", reads=("sys",))
        g.emit(f"add_vv {v}, {v}, v0, m0")
        g.emit(f"mul_vs {v}, {v}, {x_scale}, m0")
        g.emit(f"rmax_vi {vm}, {v}, 64, m0")
        g.emit(f"sub_vv {v}, {v}, {vm}, m0")
        g.emit(f"expi_vi {v}, {v}, 0, m0")
        g.emit(f"rsum_vi {vq}, {v}, 64, m0")
        g.emit(f"vreg_st {vq}, {scr[k % 2]}, x0, 0, 3", writes=(tok,), pad="sp3")
        g.emit(f"vreg_ld {vq}, {scr[k % 2]}, x0, 0, 3", reads=(tok,), pad="sp3")
        g.emit(f"vmov_vts {x}, {vq}, 0")
        g.emit(f"rcp_bf {x}, {x}, x0")
        g.emit(f"mul_bf {x}, {x}, {c_one}")
        g.emit(f"mul_vs {v}, {v}, {x}, m0")
        g.vst(v, 0, row(k), n)
    push(xv)
    for k in range(n):
        v = f"v{1 + k % 24}"
        g.vld(v, 0, row(k), n)
        g.emit(f"gemm_vv {v}, {v}, v0, m0", reads=("sys",))
        g.emit(f"add_vv {v}, {v}, v0, m0")
        g.vst(v, 0, row(k), n)
    g.sdma_st(0, xo, ctl0)
    g.blocks[-1].tail = "halt"
    return g


def sdpa_packed_asm(scale: float, Q_GMEM: int, K_GMEM: int, V_GMEM: int, O_GMEM: int,
                    SCR: int) -> tuple[str, dict]:
    """N = D = 32. ``V_GMEM`` holds V transposed, as for the C kernel.
    Returns text for ``compile_prepacked_asm``."""
    return assemble(lambda far: _build(scale, Q_GMEM, K_GMEM, V_GMEM, O_GMEM, SCR, far))
