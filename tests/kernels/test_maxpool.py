#!/usr/bin/env python3
"""Maxpool kernel on the functional simulator: multi-channel, >512-element and tiled cases.

Regression for the AlexNetSmall pool failure (scale >= 0.05): the old kernel computed
``ch * (H*W*2)``; for a 32x32 channel the compiler emitted ``muli_s ..., 2048`` whose
signed 12-bit immediate executes as ``* -2048``, so every channel after the first was
read/written at the wrong address (docs/maxpool_multichannel_fix.md).

Checks:

1. ``find_imm12_overflows`` flags scalar I-type immediates outside [-2048, 2047], and
   ``compile_c`` refuses C that makes the compiler emit one (the pre-fix kernel pattern).
2. The generated kernel for every case compiles with no such immediate.
3. Each case runs through the same ``c_emitter`` pipeline ``run_graph.py`` uses and the
   raw kernel output ``(C, H_out, W)`` is **bit-exact** against a NumPy vertical max of the
   BF16-rounded input (max of BF16 values is exact), and after the ``maxpool_post``
   horizontal pass it equals ``torch.nn.functional.max_pool2d``.

   Cases cover: one 32x32 channel block with C=3 and C=8 (the AlexNetSmall 0.05 / 0.125
   shapes; raw outputs 1536 and 4096 elements), W > 32 (column tiling), H > 32 (row
   tiling with a tail chunk), both, pool=3 with stride 1 and 2, and small shapes.
4. ``pool > 32`` is rejected with a clear error (a window must fit one scratchpad).

Run (from repo root):
    ~/.venvs/atalla/bin/python -m pytest tests/kernels/test_maxpool.py -q
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import MODELS_ROOT as _MODELS_ROOT  # noqa: E402

# (C, H, W, pool, stride)
CASES = [
    (2, 8, 8, 2, 2),       # single tile, tiny
    (3, 32, 32, 2, 2),     # AlexNetSmall --scale 0.05 first pool: in_ch_bytes = 2048
    (8, 32, 32, 2, 2),     # AlexNetSmall --scale 0.125 first pool: 4096 raw output elems
    (24, 16, 16, 2, 2),    # many channels, 512-byte stride
    (2, 40, 40, 2, 2),     # W > 32 and H > 32: column tail + row tail
    (1, 70, 40, 2, 2),     # two full row chunks + tail
    (2, 64, 64, 3, 2),     # two full column chunks, pool 3 / stride 2
    (1, 33, 65, 3, 1),     # stride 1, overlapping windows, 2 col chunks + 1-col tail
    (2, 9, 100, 2, 2),     # wide and short
    # Looped window (pool > UNROLL_MAX_POOL). The unrolled form does not compile from
    # pool = 8 ("Tree MOVMASK[...] not covered"), on main as well as after the tiling fix.
    (1, 16, 16, 5, 2),     # smallest looped pool
    (2, 20, 20, 8, 4),     # first pool size the unrolled kernel could not compile
    (2, 40, 70, 16, 3),    # looped window with row and column tiling
    (2, 70, 70, 32, 32),   # largest supported window: one output row per row chunk
]


def _bf16_round(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


def _vertical_ref(x: np.ndarray, pool: int, stride: int) -> np.ndarray:
    C, H, W = x.shape
    H_out = (H - pool) // stride + 1
    out = np.empty((C, H_out, W), dtype=np.float32)
    for oh in range(H_out):
        out[:, oh, :] = x[:, oh * stride:oh * stride + pool, :].max(axis=1)
    return out


def _post(raw: np.ndarray, pool: int, stride: int) -> np.ndarray:
    """Same horizontal pass as ``run_graph`` (``maxpool_post``)."""
    C, H_out, W = raw.shape
    W_out = (W - pool) // stride + 1
    out = np.empty((C, H_out, W_out), dtype=np.float32)
    for ow in range(W_out):
        out[:, :, ow] = raw[:, :, ow * stride:ow * stride + pool].max(axis=2)
    return out


def _child(work_dir: str) -> None:
    """Child process (needs the bare ``kernels`` name for functional_sim's package,
    which the sibling tests bind to atalla-graph's; same reason as test_gemm_schedule)."""
    if str(_MODELS_ROOT) not in sys.path:
        sys.path.append(str(_MODELS_ROOT))
    import run_graph
    from codegen import c_emitter as ce

    work = Path(work_dir)
    report = {}

    # --- 1. immediate guard -------------------------------------------------
    asm = "  addi_s x9, x9, 2047\n  muli_s x9, x9, 2048\n  addi_s x10, x8, -2048\n  subi_s x3, x4, 4095\n"
    report["guard_unit"] = ce.find_imm12_overflows(asm)
    bad_c = (
        "int main() {\n"
        "    int* cfg = (int*)60;\n"
        "    int base = *(cfg + 0);\n"
        "    int ch = *(cfg + 1);\n"
        "    int p = base + ch * 2048;\n"
        "    *(cfg + 2) = p;\n"
        "    atalla_halt();\n"
        "    return 0;\n"
        "}\n"
    )
    try:
        ce.compile_c(bad_c, str(work / "guard"), "bad_imm")
        report["guard_compile"] = "no error"
    except RuntimeError as e:
        report["guard_compile"] = str(e)

    # --- 4. pool > 32 -------------------------------------------------------
    try:
        ce._maxpool_c(64, 64, 1, 33, 33)
        report["pool33"] = "no error"
    except ValueError as e:
        report["pool33"] = str(e)

    # --- 2/3. simulate every case -------------------------------------------
    cases = json.loads((work / "cases.json").read_text())
    for idx, (C, H, W, pool, stride) in enumerate(cases):
        x = np.load(work / f"x{idx}.npy")
        H_out = (H - pool) // stride + 1
        IN_GMEM = 0x1000
        OUT_GMEM = IN_GMEM + ce._align_data(C * H * W * 2)
        img = ce.DRAMWriter()
        img.u32(ce.ADDR_TABLE + 0, IN_GMEM)
        img.u32(ce.ADDR_TABLE + 4, OUT_GMEM)
        flat = x.reshape(-1)
        for i in range(flat.size):
            img.bf16(IN_GMEM + i * 2, float(flat[i]))
        ce._write_zeros(img, OUT_GMEM, C * H_out * W)

        em = ce.LayerEmission()
        em.c_source = ce._maxpool_c(H, W, C, pool, stride)
        em.dram = img
        tag = f"maxpool_{C}x{H}x{W}_p{pool}s{stride}"
        ce.compile_and_assemble(em, str(work), tag)   # raises on imm12 overflow
        report[f"imm_{idx}"] = ce.find_imm12_overflows((work / f"{tag}.s").read_text())
        in_path = work / f"{tag}.in"
        in_path.write_text(ce.render_in_file(em))
        mem, _eu = run_graph._run_emulator(str(in_path), str(work), tag)
        raw = run_graph._read_bf16(mem, OUT_GMEM, C * H_out * W).reshape(C, H_out, W)
        np.save(work / f"raw{idx}.npy", raw)
    (work / "report.json").write_text(json.dumps(report))


def test_maxpool_kernel_on_sim():
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        (work / "cases.json").write_text(json.dumps(CASES))
        xs = []
        for idx, (C, H, W, pool, stride) in enumerate(CASES):
            # Mixed-sign data: an all-positive input would hide a "zero instead of data" bug.
            x = _bf16_round(rng.standard_normal((C, H, W)).astype(np.float32))
            xs.append(x)
            np.save(work / f"x{idx}.npy", x)
        res = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--sim-child", str(work)],
            capture_output=True, text=True,
        )
        assert res.returncode == 0, f"sim child failed:\n{res.stdout[-2000:]}\n{res.stderr[-4000:]}"
        report = json.loads((work / "report.json").read_text())

        assert [tuple(b) for b in report["guard_unit"]] == [("muli_s", 2048), ("subi_s", 4095)]
        assert "outside the signed 12-bit range" in report["guard_compile"], report["guard_compile"]
        assert "pool=33 > 32" in report["pool33"], report["pool33"]

        for idx, (C, H, W, pool, stride) in enumerate(CASES):
            name = f"C={C} H={H} W={W} pool={pool} stride={stride}"
            assert report[f"imm_{idx}"] == [], f"{name}: imm12 overflow {report[f'imm_{idx}']}"
            raw = np.load(work / f"raw{idx}.npy")
            x = xs[idx]
            np.testing.assert_array_equal(
                raw.view(np.uint32), _vertical_ref(x, pool, stride).view(np.uint32),
                err_msg=f"{name}: raw vertical max differs from NumPy",
            )
            gold = F.max_pool2d(torch.from_numpy(x)[None], kernel_size=pool, stride=stride)[0].numpy()
            np.testing.assert_array_equal(_post(raw, pool, stride), gold,
                                          err_msg=f"{name}: pooled output differs from torch")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--sim-child":
        _child(sys.argv[2])
    else:
        test_maxpool_kernel_on_sim()
        print("ok")
