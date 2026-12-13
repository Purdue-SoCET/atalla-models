"""Hand-packed training kernels: threshold_backward, sum_dim, mse_loss and
mse_loss_backward (``ATALLA_PACKED_KERNELS`` names are the same).

Same DRAM layouts and arithmetic as the ``.c`` kernels of the same names, with
the tile geometry passed as arguments instead of read from the config table.
Like the C kernels, the two-input ones process ``tile_count`` whole tiles of
``sp_rows`` rows. Packing rules are in ``packer.py``.
"""

from __future__ import annotations

import struct

from .common import TILE, sdma_ctl_val
from .packer import _Gen, assemble, row_regs


def _bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _pair(kind: str, sp_rows: int, tiles: int, A: int, B: int, OUT: int, scale: float,
          SCR: int, far: frozenset) -> _Gen:
    """A -> SP0, B -> SP1, row by row. threshold_backward: A = grad, B = x."""
    w = TILE
    g = _Gen()
    ones = g.const(-1)
    row = row_regs(g, sp_rows)
    ctl0 = g.const(sdma_ctl_val(0, sp_rows, w, w))
    ctl1 = g.const(sdma_ctl_val(1, sp_rows, w, w))
    xa, xb = g.const(A), g.const(B)
    xo = g.const(OUT)
    step = g.const(sp_rows * w * 2)
    x_scale = g.const(_bits(scale)) if kind != "threshold_backward" else None
    loss = kind == "mse_loss"
    if loss:
        g.emit("add_vv v31, v0, v0, m0")
    if tiles > 1:
        cnt = g.const(-tiles)
        top = g.label("tile")
    g.sdma_ld(0, xa, ctl0)
    g.sdma_ld(1, xb, ctl1)
    for r in range(sp_rows):
        a, b, m = f"v{1 + r % 8}", f"v{9 + r % 8}", f"m{1 + r % 8}"
        g.vld(a, 0, row(r), w)
        g.vld(b, 1, row(r), w)
        if kind == "threshold_backward":
            res = f"v{17 + r % 8}"
            g.emit(f"mgt_mvv {m}, {b}, v0, m0")
            g.emit(f"mul_vv {res}, v0, v0, m0")      # +0 in every lane
            g.emit(f"add_vv {res}, v0, {a}, {m}")
            g.vst(res, 0, row(r), w)
        elif loss:
            g.emit(f"sub_vv {a}, {a}, {b}, m0")
            g.emit(f"mul_vv {a}, {a}, {a}, m0")
            g.emit(f"add_vv v31, v31, {a}, m0")
        else:
            g.emit(f"sub_vv {a}, {a}, {b}, m0")
            g.emit(f"mul_vs {a}, {a}, {x_scale}, m0")
            g.vst(a, 0, row(r), w)
    if not loss:
        g.sdma_st(0, xo, ctl0)
        g.emit(f"add_s {xo}, {xo}, {step}")
    g.emit(f"add_s {xa}, {xa}, {step}")
    g.emit(f"add_s {xb}, {xb}, {step}")
    if tiles > 1:
        g.loop_end(cnt, ones, top, top in far)
    if loss:
        xs = g.const(SCR)
        ctl = g.const(sdma_ctl_val(0, 1, 1, 1))
        g.emit("rsum_vi v30, v31, 64, m0")
        # The compiled kernel spills the sum to DRAM here, which truncates it to BF16.
        g.emit(f"vreg_st v30, {xs}, x0, 0, 3", writes=("scr",), pad="sp3")
        g.emit(f"vreg_ld v30, {xs}, x0, 0, 3", reads=("scr",), pad="sp3")
        g.emit(f"mul_vs v30, v30, {x_scale}, m0")
        g.vst("v30", 0, row(0), 1)
        g.sdma_st(0, xo, ctl)
    g.blocks[-1].tail = "halt"
    return g


def _sum_dim(num_rows: int, num_cols: int, IN: int, OUT: int, far: frozenset) -> _Gen:
    w = min(num_cols, TILE)
    tiles = -(-num_cols // w)
    g = _Gen()
    ones = g.const(-1)
    row = row_regs(g, num_rows)
    ctl_in = g.const(sdma_ctl_val(0, num_rows, w, num_cols))
    ctl_out = g.const(sdma_ctl_val(0, 1, w, num_cols))
    xin, xout = g.const(IN), g.const(OUT)
    step = g.const(w * 2)
    if tiles > 1:
        cnt = g.const(-tiles)
        top = g.label("tile")
    g.sdma_ld(0, xin, ctl_in)
    g.vld("v1", 0, row(0), TILE)
    for r in range(1, num_rows):
        v = f"v{2 + r % 8}"
        g.vld(v, 0, row(r), TILE)
        g.emit(f"add_vv v1, v1, {v}, m0")
    g.vst("v1", 0, row(0), TILE)
    g.sdma_st(0, xout, ctl_out)
    g.emit(f"add_s {xin}, {xin}, {step}")
    g.emit(f"add_s {xout}, {xout}, {step}")
    if tiles > 1:
        g.loop_end(cnt, ones, top, top in far)
    g.blocks[-1].tail = "halt"
    return g


def pair_packed_asm(kind: str, sp_rows: int, tile_count: int, A_GMEM: int, B_GMEM: int,
                    OUT_GMEM: int, scale: float = 0.0, SCR: int = 0) -> tuple[str, dict]:
    """``kind`` is threshold_backward (A = grad, B = x), mse_loss or
    mse_loss_backward (A = x, B = y). mse_loss needs ``SCR``, 64 free bytes."""
    return assemble(lambda far: _pair(kind, sp_rows, tile_count, A_GMEM, B_GMEM, OUT_GMEM, scale, SCR, far))


def sum_dim_packed_asm(num_rows: int, num_cols: int, IN_GMEM: int, OUT_GMEM: int) -> tuple[str, dict]:
    """Column sums of a (num_rows x num_cols) matrix, num_rows <= 32."""
    return assemble(lambda far: _sum_dim(num_rows, num_cols, IN_GMEM, OUT_GMEM, far))
