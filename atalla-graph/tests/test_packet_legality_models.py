"""Every model the harness benchmarks emits RTL-legal packets by default.

For each of the seven models: ``run_graph.py --mode validate`` (default
packetizer, strict gate, seed 42, AlexNetSmall at scale 0.01) must exit 0 with
``verdict: pass`` and a ``packet_legality`` block that covers every emulated
image and has zero violating rows.  The whole-model single-program path
(``--mode schedule --verify-schedule``) is held to the same rule on ``basic``.

Needs the compiler and functional-simulator submodules; takes a few minutes
(seven emulator runs).  Not run by the github.com CI job without submodules.

    ~/.venvs/atalla/bin/python -m pytest atalla-graph/tests/test_packet_legality_models.py -q
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

GRAPH_DIR = Path(__file__).resolve().parents[1]
REPO = GRAPH_DIR.parent

MODELS = ["basic", "layernorm_smoke", "alexnet_small", "vit_micro", "gpt2_mlp", "gpt2_attn", "gpt2_block"]


def _env() -> dict:
    env = {k: v for k, v in os.environ.items()
           if k not in ("ATALLA_PACKETIZER", "ATALLA_PACKET_AUDIT", "ATALLA_GEMM_SCHEDULE")}
    compiler = env.get("ATALLA_COMPILER_PATH") or str(REPO / "aihw-ppci-compiler")
    env["PYTHONPATH"] = compiler + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def _run(tmp_path: Path, *args: str, env: dict | None = None):
    res = subprocess.run([sys.executable, "run_graph.py", *args, "--seed", "42", "--quiet",
                          "--out-dir", str(tmp_path / "out")],
                         cwd=str(GRAPH_DIR), capture_output=True, text=True, env=env or _env())
    return res


@pytest.mark.parametrize("model", MODELS)
def test_default_run_is_strict_and_rtl_legal(model, tmp_path):
    mj = tmp_path / "metrics.json"
    args = ["--model", model, "--mode", "validate", "--metrics-json", str(mj)]
    if model == "alexnet_small":
        args += ["--scale", "0.01"]
    res = _run(tmp_path, *args)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    m = json.loads(mj.read_text())
    leg = m["packet_legality"]
    assert m["verdict"] == "pass" and m["strict_pass"] is True and m["strict_end_to_end"] is True
    assert leg["packetizer"] == "compiler"
    assert leg["rtl_legal"] is True and leg["checked"] is True
    assert leg["violating_rows"] == 0 and leg["per_rule"] == {}
    emulated = [k for k in m["kernel_metrics"] if k.get("backend") == "emulator"]
    assert leg["images"] == leg["images_checked"] == len(emulated) > 0
    assert leg["rows_checked"] == m["aggregate_metrics"]["total_sched_packets"] > 0
    assert all(k["packet_violating_rows"] == 0 and k["packetizer"] == "compiler" for k in emulated)
    assert leg["checker"]["rule_fingerprint"].startswith("sha256:")
    assert "-> RTL-legal" in res.stdout              # printed even with --quiet


def test_single_program_schedule_is_rtl_legal(tmp_path):
    res = _run(tmp_path, "--model", "basic", "--mode", "schedule", "--verify-schedule")
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    report = json.loads((tmp_path / "out" / "schedule_verify.json").read_text())
    leg = report["packet_legality"]
    assert leg["packetizer"] == "compiler" and leg["rtl_legal"] is True
    assert leg["images"] == 1 and leg["violating_rows"] == 0 and leg["rows_checked"] > 0
    assert report["gate_passed"] is True and report["packet_legality_failures"] == []


def test_single_program_schedule_with_legacy_is_stamped(tmp_path):
    res = _run(tmp_path, "--model", "basic", "--mode", "schedule", "--verify-schedule",
               env={**_env(), "ATALLA_PACKETIZER": "legacy"})
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    leg = json.loads((tmp_path / "out" / "schedule_verify.json").read_text())["packet_legality"]
    assert leg["packetizer"] == "legacy" and leg["rtl_legal"] is False and leg["violating_rows"] > 0
    assert "NOT RTL-legal" in res.stdout
