"""Hand-packed LayerNorm (``ATALLA_PACKED_KERNELS=layernorm``).

Same DRAM layout and the same sequence of arithmetic as ``layernorm.py``, so
outputs match it bit for bit:

    sum  = add.bf over rows of rsum(v)             mean = sum * (1/D)
    acc  = add.bf over rows of rsum((v-mean)^2)    inv  = 1 * rcp(sqrt(acc * (1/D) + eps))
    out  = ((v - mean) * inv) * gamma + beta

Differences from the compiled kernel: a whole scratchpad of input rows is
loaded with one DMA (several groups when D is small) instead of one DMA per
row per pass, everything stays in registers, and gamma/beta are loaded once
(kept in vector registers when D <= 256).

One detail is kept on purpose: the compiled kernel spills each ``rsum``
result to DRAM and reloads it, which truncates it to BF16. The sums here make
the same round trip through a small scratch buffer (``SCR``, 128 bytes) so the
values are identical. Needs D a multiple of 32 and D <= 1024.
"""

from __future__ import annotations

import struct

from .common import TILE, sdma_ctl_val
from .packer import _Gen, assemble, row_regs


def bf16_trunc(x: float) -> int:
    """Raw BF16 the AtallaC compiler emits for a float literal (truncated)."""
    return struct.unpack("<I", struct.pack("<f", x))[0] >> 16


def layernorm_packed_supported(D: int) -> bool:
    return D % TILE == 0 and TILE <= D <= TILE * TILE


def _build(M: int, D: int, eps: float, IN: int, OUT: int, GM: int, BM: int, SCR: int, far: frozenset) -> _Gen:
    nr = D // TILE
    per_tile = TILE // nr           # groups per scratchpad load
    in_regs = nr <= 8               # gamma and beta fit in v16..v31
    g = _Gen()
    ones = g.const(-1)
    g.emit(f"mv_stm m1, {ones}")
    row = row_regs(g, min(TILE, max(nr, min(M, per_tile) * nr)))
    inv_d = g.const(bf16_trunc(float(f"{1.0 / D:.10f}")))
    c_eps = g.const(bf16_trunc(float(f"{float(eps):.8f}")))
    c_one = g.const(0x3F80)
    # Two scratch slots let two reductions overlap; with gamma/beta in the
    # scratchpad there is one register too few, so that case uses one slot.
    scr = [g.const(SCR), g.const(SCR + 64)]
    # Registers for rows being reduced. Gamma and beta take v16..v31 when they
    # are kept in registers; otherwise that space lets more rows overlap.
    if in_regs:
        spare = [*range(16 + nr, 24), *range(24 + nr, 32)]
        vt_pool = [9, 10, 11, 15] + spare[::2]
        vq_pool = [12, 13, 14] + spare[1::2]
    else:
        vt_pool = [9, 10, 11, *range(20, 28)]
        vq_pool = [12, 13, 14, 15, 28, 29, 30, 31]
    xin, xout = g.const(IN), g.const(OUT)
    step = g.const(per_tile * D * 2)
    ctl_p = g.const(sdma_ctl_val(1, nr, TILE, TILE))
    xg, xb = g.const(GM), g.const(BM)
    n_sets = 0  # scalar temporaries are handed out per group, see below
    n_spill = 0

    def reduce_into(acc: str, sv: str, src: str, first: bool) -> None:
        """acc += bf16_trunc(rsum(src)) through the scratch buffer."""
        nonlocal n_spill
        k = n_spill
        n_spill += 1
        vq, tok = f"v{vq_pool[k % len(vq_pool)]}", f"scr{k % 2}"
        g.emit(f"rsum_vi {vq}, {src}, 64, m1")
        g.emit(f"vreg_st {vq}, {scr[k % 2]}, x0, 0, 3", writes=(tok,), pad="sp3")
        g.emit(f"vreg_ld {vq}, {scr[k % 2]}, x0, 0, 3", reads=(tok,), pad="sp3")
        g.emit(f"vmov_vts {sv}, {vq}, 0")
        g.emit(f"add_bf {acc}, {'x0' if first else acc}, {sv}")

    if in_regs:
        g.sdma_ld(1, xg, ctl_p)
        for r in range(nr):
            g.vld(f"v{16 + r}", 1, row(r), TILE)
        g.sdma_ld(1, xb, ctl_p)
        for r in range(nr):
            g.vld(f"v{24 + r}", 1, row(r), TILE)
        g.free = [xg, xb, ctl_p] + g.free
    work = list(g.free)

    # Scalars per group: acc (sum, variance sum, then 1/std in place), sv, and
    # mean, which can share acc only when a group is a single row.
    per_set = 2 if nr == 1 else 3
    parts = ([(per_tile, M // per_tile)] if M >= per_tile else []) + ([(M % per_tile, 1)] if M % per_tile else [])
    n_c = n_vt = 0
    for groups, count in parts:
        g.free = list(work)
        ctl = g.const(sdma_ctl_val(0, groups * nr, TILE, TILE))
        if count > 1:
            cnt = g.const(-count)
        sets = [tuple(g.reg() for _ in range(per_set)) for _ in range(len(g.free) // per_set)]
        if count > 1:
            top = g.label("tile")
        g.sdma_ld(0, xin, ctl)
        if not in_regs:
            g.sdma_ld(1, xg, ctl_p)
        for gi in range(groups):
            acc, sv = sets[gi % len(sets)][:2]
            mean = acc if nr == 1 else sets[gi % len(sets)][2]
            t = acc
            base = gi * nr
            for r in range(nr):
                vt = f"v{vt_pool[n_vt % len(vt_pool)]}"
                n_vt += 1
                g.vld(vt, 0, row(base + r), TILE)
                reduce_into(acc, sv, vt, r == 0)
            g.emit(f"mul_bf {mean}, {acc}, {inv_d}")
            cs = []
            for r in range(nr):
                vt = f"v{vt_pool[n_vt % len(vt_pool)]}"
                n_vt += 1
                c = f"v{1 + n_c % 8}"
                n_c += 1
                cs.append(c)
                g.vld(vt, 0, row(base + r), TILE)
                g.emit(f"sub_vs {c}, {vt}, {mean}, m1")
                g.emit(f"mul_vv {vt}, {c}, {c}, m1")
                reduce_into(acc, sv, vt, r == 0)
            g.emit(f"mul_bf {t}, {acc}, {inv_d}")
            g.emit(f"add_bf {t}, {t}, {c_eps}")
            g.emit(f"sqrt_bf {t}, {t}, x0")
            g.emit(f"rcp_bf {t}, {t}, x0")
            g.emit(f"mul_bf {t}, {t}, {c_one}")
            for r in range(nr):
                if in_regs:
                    c = cs[r]
                    g.emit(f"mul_vs {c}, {c}, {t}, m1")
                    g.emit(f"mul_vv {c}, {c}, v{16 + r}, m1")
                    g.emit(f"add_vv {c}, {c}, v{24 + r}, m1")
                else:
                    c, vp = f"v{1 + r % 8}", f"v{16 + r % 4}"
                    g.vld(c, 0, row(base + r), TILE)
                    g.emit(f"sub_vs {c}, {c}, {mean}, m1")
                    g.emit(f"mul_vs {c}, {c}, {t}, m1")
                    g.vld(vp, 1, row(r), TILE)
                    g.emit(f"mul_vv {c}, {c}, {vp}, m1")
                g.vst(c, 0, row(base + r), TILE)
        if not in_regs:
            g.sdma_ld(1, xb, ctl_p)
            for gi in range(groups):
                for r in range(nr):
                    c, vp = f"v{1 + r % 8}", f"v{16 + r % 4}"
                    g.vld(c, 0, row(gi * nr + r), TILE)
                    g.vld(vp, 1, row(r), TILE)
                    g.emit(f"add_vv {c}, {c}, {vp}, m1")
                    g.vst(c, 0, row(gi * nr + r), TILE)
        g.sdma_st(0, xout, ctl)
        g.emit(f"add_s {xin}, {xin}, {step}")
        g.emit(f"add_s {xout}, {xout}, {step}")
        if count > 1:
            g.loop_end(cnt, ones, top, top in far)
    g.blocks[-1].tail = "halt"
    return g


def layernorm_packed_asm(M: int, D: int, eps: float, IN0: int, OUT0: int, GM: int, BM: int,
                         SCR: int) -> tuple[str, dict]:
    """Returns text for ``compile_prepacked_asm``. ``SCR`` is 128 free bytes of DRAM."""
    if not layernorm_packed_supported(D):
        raise ValueError(f"packed layernorm needs D % 32 == 0 and 32 <= D <= 1024, got {D}")
    return assemble(lambda far: _build(M, D, eps, IN0, OUT0, GM, BM, SCR, far))
