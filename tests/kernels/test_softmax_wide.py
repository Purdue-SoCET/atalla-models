#!/usr/bin/env python3
"""Row softmax for rows wider than one vector (``softmax_c_rows_wide``, 33..1024 elements).

Before 2026-11-29 a softmax row longer than 32 fell back to host PyTorch, so an
attention block with more than 32 tokens did not run its softmax on the simulator.
Each case runs the generated kernel on the functional simulator with the DRAM
layout ``emit_softmax`` writes (rows padded to ``nv * 32`` with
``SOFTMAX_PAD_VALUE``) and compares with a float64 softmax of the same BF16 input.

Run (from repo root):
    ~/.venvs/atalla/bin/python -m pytest tests/kernels/test_softmax_wide.py -q
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_gemm_schedule as tgs  # noqa: E402  (path setup + _bf16_round)

# (num_rows, row_len, kind)
CASES = [
    (4, 64, "normal"),      # two full vectors
    (3, 128, "causal"),     # four vectors, -1e4 above the diagonal (GPT-2 mask)
    (2, 40, "normal"),      # partial second vector (padding lanes)
    (2, 100, "spread"),     # partial fourth vector, large dynamic range
    (5, 96, "late_max"),    # row maximum in the last vector
    (1, 1024, "normal"),    # the limit: 32 vectors, a full scratchpad tile
]


def _inputs(rng, rows: int, n: int, kind: str) -> np.ndarray:
    x = rng.standard_normal((rows, n)).astype(np.float32)
    if kind == "causal":
        for r in range(rows):
            x[r, r * (n // rows) + 1:] += -1.0e4
    elif kind == "spread":
        x *= 6.0
    elif kind == "late_max":
        x[:, -3] += 9.0
    return tgs._bf16_round(x)


def _sim_child(rows: int, n: int, x_path: str, out_dir: str) -> None:
    if str(tgs._MODELS_ROOT) not in sys.path:
        sys.path.append(str(tgs._MODELS_ROOT))
    import run_graph
    from codegen import c_emitter as ce

    x = np.load(x_path)
    nv = ce._softmax_wide_vectors(n)
    stride = nv * ce.TILE
    padded = np.full((rows, stride), ce.SOFTMAX_PAD_VALUE, dtype=np.float32)
    padded[:, :n] = x
    IN_GMEM = 0x1000
    img = ce.DRAMWriter()
    img.u32(ce.ADDR_TABLE + 0, IN_GMEM)
    img.u32(ce.ADDR_TABLE + 4, 0)
    ce._write_matrix(img, IN_GMEM, padded, rows, stride)
    em = ce.LayerEmission()
    em.c_source = ce._softmax_c_rows_wide(rows, n)
    em.dram = img
    work = Path(out_dir)
    work.mkdir(parents=True, exist_ok=True)
    tag = f"softmax_{rows}x{n}"
    ce.compile_and_assemble(em, str(work), tag)
    (work / f"{tag}.in").write_text(ce.render_in_file(em))
    mem, _ = run_graph._run_emulator(str(work / f"{tag}.in"), str(work), tag)
    raw = run_graph._read_bf16(mem, IN_GMEM, rows * stride)
    np.save(work / "y.npy", ce.crop_padded_result(raw, (rows, stride, rows, n)))


def _run(rows: int, n: int, x: np.ndarray, td: Path) -> np.ndarray:
    work = td / f"{rows}x{n}"
    work.mkdir(parents=True, exist_ok=True)
    np.save(work / "x.npy", x)
    res = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--sim-child",
         str(rows), str(n), str(work / "x.npy"), str(work)],
        capture_output=True, text=True)
    assert res.returncode == 0, f"softmax {rows}x{n} child failed:\n{res.stderr[-3000:]}"
    return np.load(work / "y.npy")


def _softmax64(x: np.ndarray) -> np.ndarray:
    z = x.astype(np.float64)
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def test_wide_rows_match_reference():
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as td:
        for rows, n, kind in CASES:
            x = _inputs(rng, rows, n, kind)
            y = _run(rows, n, x, Path(td))
            ref = _softmax64(x)
            assert y.shape == ref.shape and np.isfinite(y).all(), (rows, n, kind)
            c, r = y.astype(np.float64).ravel(), ref.ravel()
            cos = float(c @ r / (np.linalg.norm(c) * np.linalg.norm(r)))
            rel = float(np.linalg.norm(c - r) / np.linalg.norm(r))
            # Same gate the model runs use; measured rel_l2 is 0.0012 to 0.0065.
            assert cos >= 0.999 and rel <= 0.02, (rows, n, kind, cos, rel)
            # Rows sum to 1 within BF16 resolution; masked entries are exactly 0.
            assert np.abs(y.sum(axis=1) - 1.0).max() < 0.02, (rows, n, kind, y.sum(axis=1))
            if kind == "causal":
                assert not y[x < -5.0e3].any()


def test_generator_limits():
    softmax = sys.modules["_atalla_emit_kernels"].softmax
    for bad in (32, 1025):
        try:
            softmax.softmax_c_rows_wide(2, bad)
        except ValueError:
            continue
        raise AssertionError(f"row_len {bad} accepted")
    assert softmax.softmax_wide_vectors(33) == 2 and softmax.softmax_wide_vectors(1024) == 32
    # Rows of at most 32 keep the single-vector kernel text.
    assert "RMAX" in softmax.softmax_c_batched(4, 32)
    assert "row_bytes" not in softmax.softmax_c_batched(4, 32)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--sim-child":
        _sim_child(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5])
    else:
        test_generator_limits()
        test_wide_rows_match_reference()
        print("ok")
