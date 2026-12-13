"""Hand-packed max pooling, vertical pass (``ATALLA_PACKED_KERNELS=maxpool``).

Same layout and arithmetic as ``maxpool.py``: per channel, H rows of W go to
SP0; each output row is the running max over ``pool`` input rows, built with
``mgt.mvv`` and a masked ``add.vv`` of zero and the candidate row; output rows
go to SP1 rows 0..H_out-1 and are stored from there, so input loads and output
stores can share a packet. The horizontal pass stays in ``run_graph`` as
before. Packing rules are in ``packer.py``.

Mask ports (two per packet) set the pace: a compare takes both, so one output
row takes 2 * pool - 1 packets, laid out by the phase hints below.
"""

from __future__ import annotations

from .common import sdma_ctl_val
from .packer import _Gen, assemble, row_regs


def _build(H: int, W: int, C: int, pool: int, stride: int, IN: int, OUT: int, far: frozenset) -> _Gen:
    h_out = (H - pool) // stride + 1
    g = _Gen()
    ones = g.const(-1)
    row = row_regs(g, H)
    ctl_in = g.const(sdma_ctl_val(0, H, W, W))
    ctl_out = g.const(sdma_ctl_val(1, h_out, W, W))
    T = 2 * pool - 1
    xin, xout = g.const(IN), g.const(OUT)
    s_in, s_out = g.const(H * W * 2), g.const(h_out * W * 2)
    if C > 1:
        cnt = g.const(-C)
        top = g.label("ch")
    g.sdma_ld(0, xin, ctl_in)
    k = 0
    for oh in range(h_out):
        best = f"v{1 + oh % 6}"
        g.vld(best, 0, row(oh * stride), W, phase=(T, T - 1))
        for p in range(1, pool):
            v, m = f"v{7 + k % 8}", f"m{1 + k % 8}"
            k += 1
            j = p - 1
            g.vld(v, 0, row(oh * stride + p), W, phase=(T, T - 2 if j == 0 else 2 * j - 1))
            g.emit(f"mgt_mvv {m}, {v}, {best}, m0", phase=(T, 2 * j))
            g.emit(f"add_vv {best}, v0, {v}, {m}", phase=(T, 2 * j + 1))
        g.vst(best, 1, row(oh), W, phase=(T, T - 1))
    g.sdma_st(1, xout, ctl_out)
    if C > 1:
        g.emit(f"add_s {xin}, {xin}, {s_in}")
        g.emit(f"add_s {xout}, {xout}, {s_out}")
        g.loop_end(cnt, ones, top, top in far)
    g.blocks[-1].tail = "halt"
    return g


def maxpool_packed_asm(H: int, W: int, C: int, pool: int, stride: int,
                       IN_GMEM: int, OUT_GMEM: int) -> tuple[str, dict]:
    """Returns text for ``compile_prepacked_asm``. Needs H <= 32 and W <= 32."""
    if H > 32 or W > 32:
        raise ValueError(f"packed maxpool needs H, W <= 32, got {H}x{W}")
    return assemble(lambda far: _build(H, W, C, pool, stride, IN_GMEM, OUT_GMEM, far))
