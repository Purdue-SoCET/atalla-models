"""Coverage accounting, --strict-coverage, and the schedule verification gate.

Run (from repo root): python -m pytest atalla-graph/tests/test_coverage_and_gate.py -q
"""
from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

GRAPH_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GRAPH_DIR))

from run_graph import (  # noqa: E402
    build_graph, load_model, run_schedule, run_validate, schedule_gate, ScheduleAccuracyError,
)

OK = {"passed": True, "cos_sim": 1.0, "rel_l2_error": 0.0, "rel_max_abs_error": 0.0}
OVER = {"passed": False, "cos_sim": 0.9998, "rel_l2_error": 0.0200424, "rel_max_abs_error": 0.0219}


def _build(model, seed=42, training=False, overrides=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mdl, x, target = load_model(model, 0.01)
    gm = build_graph(mdl, x, verbose=False, include_backward=training,
                     example_target=target if training else None,
                     loss_fn=nn.MSELoss() if training else None, overrides=overrides)
    return mdl, x, target, gm


# ── schedule gate (pure) ─────────────────────────────────────────────────────

def test_gate_intermediate_over_threshold_warns_by_default_and_fails_strict():
    comparisons = {"conv": OK, "relu_3": OVER, "out": OK}
    default = schedule_gate(comparisons, ["out"])
    assert default["passed"] is False            # all-node strict verdict is unchanged
    assert default["outputs_passed"] is True
    assert default["gate_passed"] is True
    assert default["intermediate_failures"] == ["relu_3"]
    strict = schedule_gate(comparisons, ["out"], strict_intermediates=True)
    assert strict["gate_passed"] is False


def test_gate_output_over_threshold_always_fails():
    verdict = schedule_gate({"conv": OK, "out": OVER}, ["out"])
    assert verdict["gate_passed"] is False
    assert verdict["output_failures"] == ["out"]
    assert verdict["intermediate_failures"] == []


def test_gate_comparison_error_on_intermediate_is_never_a_warning():
    broken = {"passed": False, "error": "shape mismatch"}
    verdict = schedule_gate({"conv": broken, "out": OK}, ["out"])
    assert verdict["gate_passed"] is False
    assert "conv" in verdict["output_failures"]


def test_gate_requires_at_least_one_output():
    assert schedule_gate({"conv": OK}, [])["gate_passed"] is False


# ── validate coverage ────────────────────────────────────────────────────────

def test_basic_validate_coverage_is_printed_when_quiet_and_recorded(tmp_path, capsys):
    mdl, x, _, gm = _build("basic")
    out = run_validate(gm, mdl, x, str(tmp_path), verbose=False, strict_coverage=True)
    cov = out["coverage"]
    assert (cov["emulated"], cov["numpy"], cov["skip"]) == (10, 0, 0)
    assert (cov["passthrough_layout"], cov["passthrough_ref"]) == (1, 0)
    assert cov["ops_by_backend"]["passthrough_layout"] == {"transpose": 1}
    assert cov["strict_pass"] is True
    assert out["stats"]["passthrough"] == 1      # legacy total is kept
    printed = capsys.readouterr().out
    assert "COVERAGE (validate): 11 operators = 10 emulated" in printed


def test_strict_coverage_fails_on_forced_numpy(tmp_path, capsys):
    mdl, x, _, gm = _build("basic", overrides={"nodes": {"relu": {"backend": "numpy"}}})
    out = run_validate(gm, mdl, x, str(tmp_path), verbose=False, strict_coverage=True)
    cov = out["coverage"]
    assert cov["numpy"] == 1 and cov["strict_pass"] is False
    assert [e["node"] for e in cov["not_on_simulator"]] == ["relu"]
    assert "--strict-coverage: FAIL" in capsys.readouterr().out


def test_without_strict_coverage_no_verdict(tmp_path):
    mdl, x, _, gm = _build("basic", overrides={"nodes": {"relu": {"backend": "numpy"}}})
    out = run_validate(gm, mdl, x, str(tmp_path), verbose=False)
    assert out["coverage"]["strict_pass"] is None and out["coverage"]["numpy"] == 1


def test_training_validate_does_not_inject_reference_values(tmp_path):
    """alias / cast / ones_like nodes follow the chained value, so gradient errors are real."""
    mdl, x, target, gm = _build("basic", training=True)
    out = run_validate(gm, mdl, x, str(tmp_path), verbose=False, training=True,
                       expected_output=target, strict_end_to_end=True, strict_coverage=True)
    cov = out["coverage"]
    assert cov["passthrough_ref"] == 0 and cov["strict_pass"] is True
    assert cov["emulated"] == 24 and cov["passthrough_layout"] == 18
    assert out["strict_pass"] is True
    # The loss kernel is not bit-exact, so gradients downstream of it cannot be either.
    # A zero error here would mean a reference activation was copied back in.
    grads = out["training_metrics"]["gradients"]
    assert out["training_metrics"]["loss"]["rel_l2_error"] > 0
    assert grads["output.bias"]["max_abs_error"] > 0


# ── schedule: alexnet_small seed 42 (relu_3 sits at rel_l2 0.0200424 vs 0.02) ──

@pytest.fixture(scope="module")
def alexnet_seed42():
    return _build("alexnet_small")


def test_alexnet_seed42_schedule_gates_on_outputs_and_keeps_strict_numbers(alexnet_seed42, tmp_path, capsys):
    import json
    _, x, _, gm = alexnet_seed42
    run_schedule(copy.deepcopy(gm), x, str(tmp_path), verbose=False, verify=True)
    report = json.loads((tmp_path / "schedule_verify.json").read_text())
    assert report["thresholds"] == {"cos_min": 0.999, "rel_l2_max": 0.02, "relmax_max": 0.05}
    assert report["outputs_passed"] is True and report["gate_passed"] is True
    assert report["passed"] is False             # strict all-node verdict still recorded
    assert report["intermediate_failures"] == ["relu_3"]
    assert report["comparisons"]["relu_3"]["rel_l2_error"] == pytest.approx(0.0200424, rel=1e-4)
    assert report["coverage"]["passthrough"] == 0 and report["coverage"]["host_numpy"] == 0
    printed = capsys.readouterr().out
    assert "WARNING intermediate relu_3: rel_l2=0.0200424 > 0.02" in printed
    assert "All nodes strict (21 comparisons): FAIL" in printed
    # Same program, strict gate: must still fail.
    with pytest.raises(ScheduleAccuracyError, match="relu_3"):
        run_schedule(copy.deepcopy(gm), x, str(tmp_path / "strict"), verbose=False, verify=True,
                     strict_intermediates=True)


# ── CLI ──────────────────────────────────────────────────────────────────────

def _cli(*args, cwd):
    return subprocess.run([sys.executable, str(GRAPH_DIR / "run_graph.py"), *args],
                          cwd=cwd, capture_output=True, text=True, timeout=600)


def test_cli_training_default_mode_runs_validate_and_schedule(tmp_path):
    result = _cli("--model", "basic", "--training", "--quiet", "--out-dir", str(tmp_path / "o"),
                  cwd=tmp_path)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "COVERAGE (validate): 42 operators = 24 emulated" in result.stdout
    assert "COVERAGE (schedule):" in result.stdout
    assert "NotImplementedError" not in result.stderr


def test_cli_strict_coverage_exit_code(tmp_path):
    overrides = tmp_path / "ov.json"
    overrides.write_text('{"nodes": {"relu": {"backend": "numpy"}}}')
    result = _cli("--model", "basic", "--mode", "validate", "--quiet", "--strict-coverage",
                  "--overrides", str(overrides), "--out-dir", str(tmp_path / "o"), cwd=tmp_path)
    assert result.returncode == 3, (result.returncode, result.stderr[-2000:])
    assert "--strict-coverage: FAIL" in result.stdout
    alias = _cli("--model", "basic", "--mode", "validate", "--quiet", "--no-passthrough",
                 "--out-dir", str(tmp_path / "o2"), cwd=tmp_path)
    assert alias.returncode == 0, alias.stderr[-2000:]
    assert "--strict-coverage: PASS" in alias.stdout
