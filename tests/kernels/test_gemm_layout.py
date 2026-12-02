#!/usr/bin/env python3
"""GEMM DRAM layout: partial tiles and the compiler's vector-spill band.

Two defects found while pushing model size on 2026-11-29 (docs/size_limits_2026-11-29.md):

1. Partial last tiles (``M`` or ``N`` above 32 and not a multiple of 32).  The kernel
   always moves full 32x32 tiles, so it read weight rows past ``N`` from whatever
   followed ``W'`` and wrapped the C tile into the next output row.  With a small
   ``K`` the stray rows were zero padding; from ``(Np - N) * k_stride * 2 > 4096``
   bytes they were the C region.  ``M=2, N=40, K=1024`` returned a non-finite
   element; AlexNetSmall scale 0.75 ``conv2d_1`` (256x144x432) returned garbage.
2. A weight or activation buffer covering DRAM address 2,000,000 is overwritten
   by the program's vector spills (``main``'s prologue sets x32 to 2,000,000).
   AlexNetSmall scale 1.0 ``conv2d_3`` lost 160 cells of one weight row.

Run (from repo root):
    ~/.venvs/atalla/bin/python -m pytest tests/kernels/test_gemm_layout.py -q
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_gemm_schedule as tgs  # noqa: E402

# (M, N, K): the non-finite probe shape; M and N tails together with K large enough
# that the old stray weight rows landed in C; a 33-wide case (one-element tails).
TAIL_SHAPES = [(2, 40, 1024), (40, 48, 448), (33, 33, 96)]
# W' is 320 x 3456 x 2 = 2.2 MB from 0x4000, so it covers DRAM address 2,000,000.
SPILL_SHAPE = (1, 320, 3456)


def _metrics(C: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    c, r = C.astype(np.float64).ravel(), ref.astype(np.float64).ravel()
    cos = float(c @ r / (np.linalg.norm(c) * np.linalg.norm(r)))
    return cos, float(np.linalg.norm(c - r) / np.linalg.norm(r))


def _operands(rng, M, N, K):
    A = tgs._bf16_round(rng.standard_normal((M, K)).astype(np.float32))
    W = tgs._bf16_round(rng.standard_normal((K, N)).astype(np.float32) * 0.2)
    return A, W, A.astype(np.float64) @ W.astype(np.float64)


def test_partial_tiles_with_large_k():
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as td:
        for M, N, K in TAIL_SHAPES:
            A, W, ref = _operands(rng, M, N, K)
            for sched in ("baseline", "double_buffer", "weight_stationary"):
                C, _ = tgs._run_gemm_on_sim(M, N, K, sched, A, W, Path(td))
                assert np.isfinite(C).all(), f"{sched} {M}x{N}x{K}: non-finite output"
                cos, rel = _metrics(C, ref)
                # BF16 accumulation over K/32 tiles: measured 0.004 to 0.009 here.
                assert cos >= 0.999 and rel <= 0.02, (sched, M, N, K, cos, rel)
                raw = np.load(Path(td) / f"{sched}_{M}x{N}x{K}" / "C_raw.npy")
                # The padded rows / columns stay exactly zero: zero A rows and zero
                # weight rows, and nothing outside the logical result is disturbed.
                assert not raw[M:, :].any() and not raw[:, N:].any(), (sched, M, N, K)


def _child(code: str, *args: str) -> str:
    res = subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-3000:]
    return res.stdout


_LAYOUT_CODE = r"""
import json, sys
import numpy as np
sys.path.append(sys.argv[1])
import run_graph
from codegen import c_emitter as ce

out = {}
# Full-tile shapes keep the pre-2026-11-29 addresses and extents.
for M, N, K in [(64, 64, 64), (1, 10, 40), (32, 128, 32), (1024, 1, 27)]:
    img, c, crop = ce._gemm_image(np.zeros((M, K), np.float32), np.zeros((K, N), np.float32), M, N, K)
    ks = ce._gemm_k_stride(K)
    w_old = 0x1000 + ce._align_data(M * ks * 2)
    c_old = w_old + ce._align_data(N * ks * 2)
    out[f"same_{M}x{N}x{K}"] = [c == c_old, list(crop) == [M, N, M, N],
                                max(img._bytes) == c_old + M * N * 2 + 63]
# Tail shapes are padded to the tile grid.
img, c, crop = ce._gemm_image(np.zeros((40, 100), np.float32), np.zeros((100, 48), np.float32), 40, 48, 100)
out["crop_40x48x100"] = list(crop)
# Nothing is placed in the vector-spill band, whichever operand reaches it.
band = {}
for M, N, K in [(1, 320, 3456), (300, 32, 3456), (1024, 1024, 32), (1, 280, 3456)]:
    img, c, crop = ce._gemm_image(np.zeros((M, K), np.float32), np.zeros((K, N), np.float32), M, N, K)
    band[f"{M}x{N}x{K}"] = [not any(a in img._bytes for a in range(ce.VEC_SPILL_LO, ce.VEC_SPILL_HI)),
                             max(img._bytes) > ce.VEC_SPILL_HI]
out["band"] = band
out["place"] = [ce._place(0x1000, 64), ce._place(ce.VEC_SPILL_LO - 64, 64), ce._place(ce.VEC_SPILL_LO - 64, 65),
                ce._place(ce.VEC_SPILL_LO + 8, 2), ce._place(ce.VEC_SPILL_HI, 10), ce._place(0x1000, 4_000_000)]

# The guard: an image with data where this program spills vectors is refused.
asm = ("main:\n       lui_s x32, 15625\n       addi_s x32, x32, 0\n       addi_s x33, x32, 0\n"
       "       addi_s x32, x32, -192\nf:\n       addi_s x32, x32, -128\n")
out["region"] = list(ce.vector_spill_region(asm))
bad = ce.DRAMWriter(); bad.bf16(2_000_000 - 100, 1.0)
ok = ce.DRAMWriter(); ok.bf16(0x1000, 1.0); ok.bf16(ce.VEC_SPILL_HI, 1.0)
def refused(dram, text):
    try:
        ce.check_vector_spill_band(text, dram, "t")
    except RuntimeError as e:
        return "vector-spill" in str(e)
    return False
out["guard"] = [refused(bad, asm), refused(ok, asm), refused(bad, "main:\n       addi_s x9, x0, 1\n")]
# A compiler that moves the spill top is still caught (stale layout constants).
moved = asm.replace("15625", "31250")
far = ce.DRAMWriter(); far.bf16(4_000_000 - 64, 1.0)
out["guard_moved"] = [refused(far, moved), refused(ok, moved)]
# Elementwise emitters use the same placement (relu: 4096 elements keeps the old
# addresses; 1.1 M elements would cover the band from 0x1000).
from graph.tile_planner import TileConfig
ce.get_node_shape = lambda n: None
elt = {}
for total in (4096, 400_000, 1_100_000):
    em = ce.emit_relu(None, np.zeros(total, np.float32), TileConfig("relu", dict(total_elements=total, width=32)))
    elt[str(total)] = [em.output_addr,
                       not any(a in em.dram._bytes for a in range(ce.VEC_SPILL_LO, ce.VEC_SPILL_HI))]
out["relu"] = elt
# Softmax is one in-place buffer: 1024 rows x 1024 (2 MB) must start above the band.
class _N:
    args = (None,)
ce.get_node_shape = lambda n: (1024, 1024)
sm = ce.emit_softmax(_N(), np.zeros((1024, 1024), np.float32),
                     TileConfig("softmax", dict(num_rows=1024, row_len=1024, softmax_dim=1)))
out["softmax_1024"] = [sm.output_addr, not any(a in sm.dram._bytes for a in range(ce.VEC_SPILL_LO, ce.VEC_SPILL_HI))]
ce.get_node_shape = lambda n: (32, 32)
sm = ce.emit_softmax(_N(), np.zeros((32, 32), np.float32),
                     TileConfig("softmax", dict(num_rows=32, row_len=32, softmax_dim=1)))
out["softmax_32"] = sm.output_addr
print(json.dumps(out))
"""


def test_layout_and_spill_guard():
    out = json.loads(_child(_LAYOUT_CODE, str(tgs._MODELS_ROOT)))
    for key, flags in out.items():
        if key.startswith("same_"):
            assert all(flags), (key, flags)
    assert out["crop_40x48x100"] == [64, 64, 40, 48]
    for shape, (clear, above) in out["band"].items():
        assert clear, f"{shape}: data inside the vector-spill band"
        assert above, f"{shape}: expected an operand above the band"
    lo, hi = 0x1E0000, 0x1E9000
    assert out["place"] == [0x1000, lo - 64, hi, hi, hi, hi]
    assert out["region"] == [2_000_000 - 320, 2_000_000]
    assert out["guard"] == [True, False, False]
    assert out["guard_moved"] == [True, False]
    assert out["relu"]["4096"] == [0x4000, True] and out["relu"]["400000"] == [0xC6000, True]
    assert out["relu"]["1100000"][1] and out["relu"]["1100000"][0] > hi
    assert out["softmax_1024"] == [hi, True] and out["softmax_32"] == 0x1000


def test_weights_across_spill_band_on_sim():
    """W' spans DRAM address 2,000,000: before the fix one output column was off by ~89."""
    M, N, K = SPILL_SHAPE
    rng = np.random.default_rng(42)
    A, W, ref = _operands(rng, M, N, K)
    with tempfile.TemporaryDirectory() as td:
        C, _ = tgs._run_gemm_on_sim(M, N, K, "baseline", A, W, Path(td))
    assert np.isfinite(C).all()
    cos, rel = _metrics(C, ref)
    # 108 K tiles of BF16 accumulation: measured rel_l2 0.0123, worst element 1.05.
    assert cos >= 0.999 and rel <= 0.02, (cos, rel)
    assert float(np.abs(C - ref).max()) < 3.0


if __name__ == "__main__":
    test_layout_and_spill_guard()
    test_partial_tiles_with_large_k()
    test_weights_across_spill_band_on_sim()
    print("ok")
