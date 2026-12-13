"""Hand-packed element-wise add / multiply (``ATALLA_PACKED_KERNELS=add,mul``).

Same DRAM layout and arithmetic as ``add.py`` / ``mul.py``: A rows go to SP0,
B rows to SP1, each row is one ``add.vv`` or ``mul.vv``, results return through
SP0. The last tile covers only the rows that exist (the AtallaC kernel always
moves a full tile). Packing rules are in ``packer.py``.
"""

from __future__ import annotations

import math

from .common import TILE, sdma_ctl_val
from .packer import _Gen, assemble, row_regs


def _build(op: str, total: int, width: int, A: int, B: int, C: int, far: frozenset) -> _Gen:
    rows = math.ceil(total / width)
    g = _Gen()
    ones = g.const(-1)
    g.emit(f"mv_stm m1, {ones}")
    row = row_regs(g, min(rows, TILE))
    xa, xb, xc = g.const(A), g.const(B), g.const(C)
    step = g.const(TILE * width * 2)
    parts = ([(TILE, rows // TILE)] if rows >= TILE else []) + ([(rows % TILE, 1)] if rows % TILE else [])
    for n, count in parts:
        ctl0 = g.const(sdma_ctl_val(0, n, width, width))
        ctl1 = g.const(sdma_ctl_val(1, n, width, width))
        if count > 1:
            cnt = g.const(-count)
            top = g.label("tile")
        g.sdma_ld(0, xa, ctl0)
        g.sdma_ld(1, xb, ctl1)
        # Two packets per row (four mask-port uses): loads on even packets,
        # the op and the previous row's store on odd ones.
        for r in range(n):
            where = row(r)
            va, vb = f"v{1 + r % 8}", f"v{9 + r % 8}"
            g.vld(va, 0, where, width, phase=(2, 0))
            g.vld(vb, 1, where, width, phase=(2, 0))
            g.emit(f"{op}_vv {va}, {va}, {vb}, m1", phase=(2, 1))
            g.vst(va, 0, where, width, phase=(2, 1))
        g.sdma_st(0, xc, ctl0)
        for x in (xa, xb, xc):
            g.emit(f"add_s {x}, {x}, {step}")
        if count > 1:
            g.loop_end(cnt, ones, top, top in far)
    g.blocks[-1].tail = "halt"
    return g


def eltwise_packed_asm(op: str, total: int, width: int, A_GMEM: int, B_GMEM: int, C_GMEM: int) -> tuple[str, dict]:
    """``op`` is ``add`` or ``mul``. Returns text for ``compile_prepacked_asm``."""
    if op not in ("add", "mul"):
        raise ValueError(op)
    return assemble(lambda far: _build(op, total, width, A_GMEM, B_GMEM, C_GMEM, far))
