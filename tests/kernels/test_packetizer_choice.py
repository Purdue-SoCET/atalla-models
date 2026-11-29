#!/usr/bin/env python3
"""``ATALLA_PACKETIZER=legacy|compiler`` in ``codegen/c_emitter.py``.

For a partial-tile 40x20x100 GEMM built through the same ``c_emitter`` pipeline
``run_graph.py`` uses:

1. Both packetizers produce an image that runs on the functional simulator and
   the two results agree bit-for-bit (the packetizer may only change packing).
2. The image scheduled by the compiler's packetizer passes the compiler's own
   ``ci/packet_legality.audit_image`` with zero violating packet rows.  (The
   legacy ``schedule_program`` image is audited too and its violation count is
   printed, not asserted: it does not model the per-functional-unit limits.)

Skipped when the pinned compiler has no ``ci/packet_legality.py`` or the
simulator checkout is not a directory named ``functional_sim`` (the checker
imports it as the ``functional_sim`` package).

Run (from repo root):
    ~/.venvs/atalla/bin/python -m pytest tests/kernels/test_packetizer_choice.py -q
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import REPO_PPCI as _REPO_PPCI, SIM_ROOT as _SIM_ROOT, MODELS_ROOT as _MODELS_ROOT  # noqa: E402

SHAPE = (40, 20, 100)
PACKETIZERS = ("legacy", "compiler")


def _build_child(packetizer: str, a_path: str, w_path: str, out_dir: str) -> None:
    """Child process: build + emulate one GEMM with ``ATALLA_PACKETIZER`` set."""
    assert os.environ.get("ATALLA_PACKETIZER") == packetizer
    if str(_MODELS_ROOT) not in sys.path:
        sys.path.append(str(_MODELS_ROOT))  # after functional_sim so bare `kernels` stays the sim's
    import run_graph  # sets up functional_sim / compiler import paths
    from codegen import c_emitter as ce

    assert ce.packetizer_choice() == packetizer
    M, N, K = SHAPE
    A = np.load(a_path)
    W = np.load(w_path)
    ks = ce._gemm_k_stride(K)
    A_GMEM = 0x1000
    W_GMEM = A_GMEM + ce._align_data(M * ks * 2)
    C_GMEM = W_GMEM + ce._align_data(N * ks * 2)
    Z_GMEM = C_GMEM + M * N * 2

    img = ce.DRAMWriter()
    ce._write_gemm_params(img, A_GMEM, W_GMEM, C_GMEM, M, N, K, Z_GMEM)
    ce._write_matrix(img, A_GMEM, ce._padded_gemm_a(A, K), M, ks)
    ce._write_gemm_rhs_weight(img, W_GMEM, W)
    ce._write_zeros(img, C_GMEM, M * N)
    ce._write_zeros(img, Z_GMEM, ce.TILE)

    em = ce.LayerEmission()
    em.c_source = ce._gemm_c(M, N, K, schedule="baseline")
    em.dram = img
    work = Path(out_dir)
    work.mkdir(parents=True, exist_ok=True)
    ce.compile_and_assemble(em, str(work), "gemm")
    in_path = work / "gemm.in"
    in_path.write_text(ce.render_in_file(em))
    mem, _eu = run_graph._run_emulator(str(in_path), str(work), "gemm")
    np.save(work / "C.npy", run_graph._read_bf16(mem, C_GMEM, M * N).reshape(M, N))
    (work / "sched.json").write_text(json.dumps(
        {"packets": em.sched_packets, "slots": em.sched_slots_filled}))


_AUDIT_SNIPPET = """
import json, sys
from pathlib import Path
sys.path[:0] = [sys.argv[1], sys.argv[2]]
from ci.packet_legality import audit_image
rows, errors = audit_image(Path(sys.argv[3]))
print(json.dumps({"rows": rows, "violations": len(errors), "first": errors[:3]}))
"""


def _audit(in_path: Path) -> dict:
    res = subprocess.run(
        [sys.executable, "-c", _AUDIT_SNIPPET, str(_SIM_ROOT.parent), str(_REPO_PPCI), str(in_path)],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, f"packet_legality audit failed:\n{res.stderr[-3000:]}"
    return json.loads(res.stdout.strip().splitlines()[-1])


def test_packetizers_agree_and_compiler_packets_are_legal():
    if not (_REPO_PPCI / "ci" / "packet_legality.py").exists():
        pytest.skip("pinned compiler has no ci/packet_legality.py")
    if _SIM_ROOT.name != "functional_sim":
        pytest.skip("packet_legality imports the simulator as the `functional_sim` package")

    M, N, K = SHAPE
    rng = np.random.default_rng(42)
    A = rng.standard_normal((M, K)).astype(np.float32)
    W = (rng.standard_normal((K, N)) * 0.2).astype(np.float32)
    outs, audits, scheds = {}, {}, {}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        a_path, w_path = tmp / "A.npy", tmp / "W.npy"
        np.save(a_path, A)
        np.save(w_path, W)
        for pk in PACKETIZERS:
            work = tmp / pk
            env = {**os.environ, "ATALLA_PACKETIZER": pk}
            env.pop("ATALLA_GEMM_SCHEDULE", None)
            res = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--build-child",
                 pk, str(a_path), str(w_path), str(work)],
                capture_output=True, text=True, env=env,
            )
            assert res.returncode == 0, f"build child failed ({pk}):\n{res.stderr[-3000:]}"
            outs[pk] = np.load(work / "C.npy")
            scheds[pk] = json.loads((work / "sched.json").read_text())
            audits[pk] = _audit(work / "gemm.in")
            print(f"  {pk}: {scheds[pk]['packets']} packets, "
                  f"{audits[pk]['violations']} of {audits[pk]['rows']} rows violate packet_legality")

    ref = A @ W
    for pk in PACKETIZERS:
        c, r = outs[pk].flatten(), ref.flatten()
        cos = float(np.dot(c, r) / (np.linalg.norm(c) * np.linalg.norm(r)))
        assert cos >= 0.999, f"{pk}: cosine {cos}"
    np.testing.assert_array_equal(
        outs["legacy"].view(np.uint32), outs["compiler"].view(np.uint32),
        err_msg="packetizers changed the numerical result",
    )
    assert audits["compiler"]["violations"] == 0, audits["compiler"]


def test_packetizer_env_validation(monkeypatch):
    """Selection logic only; runs in a child so `codegen` imports stay isolated."""
    code = (
        "import os, sys; sys.path.append(sys.argv[1]); import run_graph\n"
        "from codegen import c_emitter as ce\n"
        "os.environ.pop('ATALLA_PACKETIZER', None); assert ce.packetizer_choice() == 'legacy'\n"
        "os.environ['ATALLA_PACKETIZER'] = 'Compiler'; assert ce.packetizer_choice() == 'compiler'\n"
        "os.environ['ATALLA_PACKETIZER'] = 'bogus'\n"
        "try:\n    ce.packetizer_choice()\nexcept ValueError:\n    pass\nelse:\n    raise SystemExit('bogus accepted')\n"
    )
    res = subprocess.run([sys.executable, "-c", code, str(_MODELS_ROOT)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:] + res.stdout[-500:]


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--build-child":
        _build_child(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    else:
        test_packetizers_agree_and_compiler_packets_are_legal()
        print("ok")
