"""Hand-packed row-at-a-time kernels: ReLU and GELU (horner, tanh).

Each loads up to 32 rows into SP0 with one DMA, applies the same vector
operations as the AtallaC kernel to every row, and stores the tile back
(``ATALLA_PACKED_KERNELS=relu,gelu``). Operation order and operand choice
follow the compiled code so results are bit-identical, including the copy
(``add.vv`` with zero under m0, which is all ones at reset) that precedes a
masked write and turns -0 into +0. Packing rules are in ``packer.py``.
"""

from __future__ import annotations

import math
import struct

from .common import TILE, sdma_ctl_val
from .packer import _Gen, assemble, row_regs


def _bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _relu_row(g: _Gen, k: int, c: dict) -> str:
    v, m = f"v{1 + k % 12}", f"m{1 + k % 8}"
    # Six mask-port uses per row and two per packet: three packets per row,
    # (compare) (copy, previous row's store) (multiply, next row's load).
    g.emit(f"mlt_mvv {m}, {v}, v0, m0", phase=(3, 0))
    g.emit(f"add_vv {v}, {v}, v0, m0", phase=(3, 1))
    g.emit(f"mul_vs {v}, {v}, x0, {m}", phase=(3, 2))
    return v


def _horner_row(g: _Gen, k: int, c: dict) -> str:
    b = 1 + 3 * (k % 5)
    x, x2, t = f"v{b}", f"v{b + 1}", f"v{b + 2}"
    mg, ml = f"m{1 + 2 * (k % 4)}", f"m{2 + 2 * (k % 4)}"
    g.emit(f"mul_vv {x2}, {x}, {x}, m0")
    g.emit(f"mul_vs {t}, {x2}, {c['c6']}, m0")
    g.emit(f"add_vs {t}, {t}, {c['c4']}, m0")
    g.emit(f"mul_vv {t}, {t}, {x2}, m0")
    g.emit(f"add_vs {t}, {t}, {c['c2']}, m0")
    g.emit(f"mul_vv {t}, {t}, {x2}, m0")
    g.emit(f"add_vs {t}, {t}, {c['c0']}, m0")
    g.emit(f"mul_vs {x2}, {x}, {c['half']}, m0")
    g.emit(f"add_vv {t}, {t}, {x2}, m0")
    g.emit(f"mgt_mvs {mg}, {x}, {c['pos']}, m0")
    g.emit(f"mlt_mvs {ml}, {x}, {c['neg']}, m0")
    g.emit(f"add_vv {t}, v0, {x}, {mg}")
    g.emit(f"mul_vs {t}, v0, x0, {ml}")
    return t


def _tanh_row(g: _Gen, k: int, c: dict) -> str:
    b = 1 + 5 * (k % 3)
    x, a, z, zsq, p = (f"v{b + i}" for i in range(5))
    mg, ml = f"m{1 + 2 * (k % 4)}", f"m{2 + 2 * (k % 4)}"
    g.emit(f"mul_vv {a}, {x}, {x}, m0")            # x^2
    g.emit(f"mul_vv {a}, {a}, {x}, m0")            # x^3
    g.emit(f"mul_vs {z}, {x}, {c['k1']}, m0")
    g.emit(f"mul_vs {a}, {a}, {c['k3']}, m0")
    g.emit(f"add_vv {z}, {z}, {a}, m0")
    g.emit(f"mul_vv {zsq}, {z}, {z}, m0")
    g.emit(f"mul_vs {p}, {zsq}, {c['c6']}, m0")
    g.emit(f"add_vs {p}, {p}, {c['c4']}, m0")
    g.emit(f"mul_vv {p}, {p}, {zsq}, m0")
    g.emit(f"add_vs {p}, {p}, {c['c2']}, m0")
    g.emit(f"mul_vv {p}, {p}, {zsq}, m0")
    g.emit(f"add_vs {p}, {p}, {c['c0']}, m0")
    g.emit(f"mul_vv {p}, {z}, {p}, m0")            # tanh estimate
    g.emit(f"mgt_mvs {mg}, {z}, {c['pos']}, m0")
    g.emit(f"mlt_mvs {ml}, {z}, {c['neg']}, m0")
    g.emit(f"add_vs {p}, v0, {c['one']}, {mg}")
    g.emit(f"add_vs {p}, v0, {c['neg_one']}, {ml}")
    g.emit(f"add_vs {p}, {p}, {c['one']}, m0")
    g.emit(f"mul_vs {a}, {x}, {c['half']}, m0")
    g.emit(f"mul_vv {p}, {a}, {p}, m0")
    return p


_KINDS = {
    "relu": (_relu_row, (), 12),
    "gelu_horner": (_horner_row, ("c6", "c4", "c2", "c0", "half", "pos", "neg"), 3),
    "gelu_tanh": (_tanh_row, ("k1", "k3", "c6", "c4", "c2", "c0", "one", "neg_one", "half", "pos", "neg"), 5),
}


def _build(kind: str, rows: int, width: int, IN: int, OUT: int, coeffs, far: frozenset) -> _Gen:
    fn, names, per_row = _KINDS[kind]
    g = _Gen()
    ones = g.const(-1)
    row = row_regs(g, min(rows, TILE))
    c = {n: g.const(_bits(v)) for n, v in zip(names, coeffs)}
    xin, xout = g.const(IN), g.const(OUT)
    step = g.const(TILE * width * 2)
    parts = ([(TILE, rows // TILE)] if rows >= TILE else []) + ([(rows % TILE, 1)] if rows % TILE else [])
    k = 0
    for n, count in parts:
        ctl = g.const(sdma_ctl_val(0, n, width, width))
        if count > 1:
            cnt = g.const(-count)
            top = g.label("tile")
        g.sdma_ld(0, xin, ctl)
        for r in range(n):
            src = f"v{1 + k % 12}" if per_row == 12 else f"v{1 + per_row * (k % (15 // per_row))}"
            relu = kind == "relu"
            g.vld(src, 0, row(r), width, phase=(3, 2) if relu else None)
            out = fn(g, k, c)
            g.vst(out, 0, row(r), width, phase=(3, 1) if relu else None)
            k += 1
        g.sdma_st(0, xout, ctl)
        g.emit(f"add_s {xin}, {xin}, {step}")
        g.emit(f"add_s {xout}, {xout}, {step}")
        if count > 1:
            g.loop_end(cnt, ones, top, top in far)
    g.blocks[-1].tail = "halt"
    return g


def rowmap_packed_asm(kind: str, total: int, width: int, IN_GMEM: int, OUT_GMEM: int,
                      coeffs=()) -> tuple[str, dict]:
    """``kind`` is relu, gelu_horner or gelu_tanh; ``coeffs`` are the GELU
    constants in config-table order. Returns text for ``compile_prepacked_asm``."""
    rows = math.ceil(total / width)
    return assemble(lambda far: _build(kind, rows, width, IN_GMEM, OUT_GMEM, coeffs, far))
