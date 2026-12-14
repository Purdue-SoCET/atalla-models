"""Hand-packed row-wise softmax (``ATALLA_PACKED_KERNELS=softmax``).

Same DRAM layout (in place) and arithmetic as ``softmax_c_batched``:

    m = rmax(v); e = exp(v - m); out = e * (1 * rcp(rsum(e)))

Up to 32 rows are loaded with one DMA instead of one DMA per row, and nothing
goes through the stack. As in ``layernorm_packed.py``, the ``rsum`` result makes
a round trip through a DRAM scratch buffer (``SCR``, 128 bytes) because the
compiled kernel's spill truncates it to BF16 there. Packing rules are in
``packer.py``.
"""

from __future__ import annotations

from .common import TILE, sdma_ctl_val
from .packer import _Gen, assemble, row_regs


def _build(num_rows: int, row_len: int, IN: int, SCR: int, far: frozenset) -> _Gen:
    w = row_len
    g = _Gen()
    mask = g.const(-1 if w == TILE else (1 << w) - 1)
    g.emit(f"mv_stm m1, {mask}")
    ones = mask if w == TILE else g.const(-1)
    row = row_regs(g, min(num_rows, TILE))
    c_one = g.const(0x3F80)
    scr = [g.const(SCR), g.const(SCR + 64)]
    xin = g.const(IN)
    step = g.const(TILE * w * 2)
    work = list(g.free)
    parts = ([(TILE, num_rows // TILE)] if num_rows >= TILE else []) + \
            ([(num_rows % TILE, 1)] if num_rows % TILE else [])
    k = 0
    for n, count in parts:
        g.free = list(work)
        ctl = g.const(sdma_ctl_val(0, n, w, w))
        if count > 1:
            cnt = g.const(-count)
        temps = list(g.free)
        if count > 1:
            top = g.label("tile")
        g.sdma_ld(0, xin, ctl)
        for r in range(n):
            # Wide pools: a row is in flight for about 150 cycles, so many overlap.
            v, vm, vq = f"v{1 + k % 16}", f"v{17 + k % 8}", f"v{25 + k % 6}"
            x, tok = temps[k % len(temps)], f"scr{k % 2}"
            g.vld(v, 0, row(r), w)
            g.emit(f"rmax_vi {vm}, {v}, 64, m1")
            g.emit(f"sub_vv {v}, {v}, {vm}, m1")
            g.emit(f"expi_vi {v}, {v}, 0, m1")
            g.emit(f"rsum_vi {vq}, {v}, 64, m1")
            g.emit(f"vreg_st {vq}, {scr[k % 2]}, x0, 0, 3", writes=(tok,), pad="sp3")
            g.emit(f"vreg_ld {vq}, {scr[k % 2]}, x0, 0, 3", reads=(tok,), pad="sp3")
            g.emit(f"vmov_vts {x}, {vq}, 0")
            g.emit(f"rcp_bf {x}, {x}, x0")
            g.emit(f"mul_bf {x}, {x}, {c_one}")
            g.emit(f"mul_vs {v}, {v}, {x}, m1")
            g.vst(v, 0, row(r), w)
            k += 1
        g.sdma_st(0, xin, ctl)
        g.emit(f"add_s {xin}, {xin}, {step}")
        if count > 1:
            g.loop_end(cnt, ones, top, top in far)
    g.blocks[-1].tail = "halt"
    return g


def softmax_packed_asm(num_rows: int, row_len: int, IN_GMEM: int, SCR: int) -> tuple[str, dict]:
    """Returns text for ``compile_prepacked_asm``. ``SCR`` is 128 free bytes of DRAM."""
    if not 1 <= row_len <= TILE:
        raise ValueError(f"packed softmax needs row_len <= {TILE}, got {row_len}")
    return assemble(lambda far: _build(num_rows, row_len, IN_GMEM, SCR, far))
