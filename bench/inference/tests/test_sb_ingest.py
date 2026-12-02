"""Ingest / parsing tests for bench/inference/sb_ingest.py.

No compiler, simulator, torch or numpy is needed: the fixture is the raw/
directory of a real `basic` run (atalla-inference 0707ac4, atalla-kernels
760e389, compiler 4830deaa, functional sim d3bff9d, atalla-sim 42245aa) with
local paths replaced by placeholders and the per-packet profile cut to three
rows.

    python -m pytest -q bench/inference/tests
"""
from __future__ import annotations

import csv
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "fixtures" / "basic_run"

_spec = importlib.util.spec_from_file_location("sb_ingest", HERE.parent / "sb_ingest.py")
sb_ingest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sb_ingest)


@pytest.fixture(scope="module")
def summary():
    config = json.loads((FIXTURE / "config.json").read_text())
    return sb_ingest.summarize(FIXTURE / "raw", config)


def test_schedule_call_parser():
    text = """
static GlobalTile *tensor_x_ref = &tensor_x_gt;
int helper_kernel(void);
int run_graph(void) {
    if (matmul_kernel((GlobalTile *)&tensor_x_ref, (GlobalTile *)&tensor_weights_0_ref, (GlobalTile *)&tensor_matmul_ref) != 0) return -1;
    if (add_kernel((GlobalTile *)&tensor_relu_1_ref, (GlobalTile *)&tensor_relu_ref, (GlobalTile *)&tensor_add_2_ref, 1056964608) != 0) return -1;
    if (maxpool_kernel((GlobalTile *)&tensor_relu_ref, (GlobalTile *)&tensor_pool_ref, 2, 2, 2, 2, 0, 0, 1, 1, 0) != 0) return -1;
    return 0;
}
"""
    calls = sb_ingest.parse_schedule_calls(text)
    assert [c["abi_symbol"] for c in calls] == ["matmul_kernel", "add_kernel", "maxpool_kernel"]
    assert calls[0]["tensors"] == ["x", "weights_0", "matmul"]
    assert calls[1]["tensors"] == ["relu_1", "relu", "add_2"]
    assert [c["index"] for c in calls] == [0, 1, 2]


def test_calls_match_bindings_skipping_folded_nodes():
    bindings = [
        {"node": "relu", "abi_symbol": "relu_kernel"},
        {"node": "relu_1", "abi_symbol": "relu_kernel"},
        {"node": "mul", "abi_symbol": "mul_scalar_kernel"},      # folded: no call
        {"node": "add_2", "abi_symbol": "add_kernel"},
    ]
    calls = [
        {"index": 0, "abi_symbol": "relu_kernel", "tensors": ["add", "relu"]},
        {"index": 1, "abi_symbol": "relu_kernel", "tensors": ["add_1", "relu_1"]},
        {"index": 2, "abi_symbol": "add_kernel", "tensors": ["relu_1", "relu", "add_2"]},
        {"index": 3, "abi_symbol": "conv_kernel", "tensors": ["nope"]},
    ]
    got = sb_ingest.match_calls_to_bindings(calls, bindings)
    assert [b and b["node"] for b in got] == ["relu", "relu_1", "add_2", None]


def test_perf_out_parser():
    d = sb_ingest.parse_perf_out("flops_total: 213914\nbytes_written: 18432.0\n"
                                 "arithmetic_intensity: 3.73\nnot a metric line\nname: text\n")
    assert d == {"flops_total": 213914, "bytes_written": 18432, "arithmetic_intensity": 3.73}
    assert isinstance(d["bytes_written"], int)


def test_cycle_shares_sum_to_one_and_group_stalls():
    b = {"issue": 50, "frontend:icache": 10, "frontend:refill": 20, "stall:hazard:sdma": 10,
         "stall:hazard:branch": 4, "stall:regfile": 4, "halt:drain": 2}
    s = sb_ingest.cycle_shares(b, 100)
    assert s["issue"] == 0.5 and s["frontend_icache_miss"] == 0.1
    assert s["stall_register_hazard"] == pytest.approx(0.14)
    assert s["stall_other"] == pytest.approx(0.04)
    assert list(s["stall_hazard_waiting_on"]) == ["sdma", "branch"]
    total = sum(v for k, v in s.items() if k != "stall_hazard_waiting_on")
    assert total == pytest.approx(1.0)


def test_group_mix_keeps_every_instruction():
    mix = {"scalar_alu": 5, "branch": 3, "gemm": 2, "weight_load": 2, "vreg_load": 4,
           "sdma_load": 1, "something_new": 7}
    g = sb_ingest.group_mix(mix)
    assert g["systolic"] == 4 and g["other"] == 7
    assert sum(g.values()) == sum(mix.values())


def test_summary_has_every_harness_key(summary):
    missing = [k for k in sb_ingest.HARNESS_SUMMARY_KEYS if k not in summary]
    assert not missing
    for row in summary["layers"]:
        assert not [k for k in sb_ingest.HARNESS_LAYER_KEYS if k not in row]


def test_harness_key_list_matches_run_benchmark():
    """The key list is copied from bench/run_benchmark.py; fail if that drifts."""
    spec = importlib.util.spec_from_file_location("run_benchmark", HERE.parents[1] / "run_benchmark.py")
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    legacy = rb.summarize({"kernel_metrics": [{"name": "n"}]}, {})
    assert set(legacy) - {"notes"} <= set(sb_ingest.HARNESS_SUMMARY_KEYS)
    assert set(legacy["layers"][0]) <= set(sb_ingest.HARNESS_LAYER_KEYS)
    assert set(legacy["provenance"]) == {
        "atalla_models_sha", "atalla_models_branch", "compiler_sha", "functional_sim_sha",
        "python", "torch", "numpy", "hostname"}
    assert rb.RETIRED_CLASSES == sb_ingest.RETIRED_CLASSES


def test_basic_fixture_headline_numbers(summary):
    # measured 2026-11-29 on the verified set; see docs/baselines-inference-2026-11-29
    assert summary["cycles"] == 36940
    assert summary["stalls"] == 13315
    assert summary["dyn_packets"] == 16393
    assert summary["dyn_packets_non_nop"] == 5205
    assert summary["retired_instructions"] == 5666
    assert summary["sched_packets"] == 1062
    assert summary["flops"] == 213914
    assert summary["bytes_total"] == 38912 + 18432
    assert summary["strict_pass"] is True and summary["strict_fail_reasons"] == []
    assert summary["final_cosine"] == 1.0
    assert summary["emulated_layer_count"] == 9
    assert summary["coverage_emulated"] == 10      # mul has a binding but is folded into add_2
    assert summary["validate_inputs"].startswith("chained")


def test_basic_fixture_layers(summary):
    rows = summary["layers"]
    assert [r["node"] for r in rows] == ["matmul", "add", "relu", "matmul_1", "add_1", "relu_1",
                                         "add_2", "matmul_2", "add_3"]
    assert [r["abi_symbol"] for r in rows] == ["matmul_kernel", "add_kernel", "relu_kernel"] * 2 + \
        ["add_kernel", "matmul_kernel", "add_kernel"]
    assert all(r["passed"] and r["bit_exact_functional_vs_cycle"] for r in rows)
    assert all(r["accuracy_source"].startswith("atalla-inference numerical_report.json") for r in rows)
    st = summary["inference_stack"]
    non_layer = st["attribution"]["cycle_accurate_non_layer"]
    # every cycle is charged exactly once
    assert sum(r["cycles"] for r in rows) + non_layer["glue"]["cycles"] + \
        non_layer["halt_drain"]["cycles"] == summary["cycles"]
    for r in rows:
        assert sum(r["cycle_breakdown"].values()) == r["cycles"]
        assert sum(r["cycles_by_function"].values()) == r["cycles"]
        assert r["ca_ops_issued"] == sum(r["instruction_mix_by_unit"].values())
    # per-layer functional deltas + glue add up to the simulator's own totals
    glue = st["attribution"]["functional_non_layer"]["glue"]["perf_delta"]
    assert sum(r["dyn_packets"] for r in rows) + glue["packets_executed"] == summary["dyn_packets"]
    assert sum(r["retired_instructions"] for r in rows) + glue["assembly_instructions_executed"] \
        == summary["retired_instructions"]
    assert sum(r["flops"] for r in rows) + glue["flops_total"] == summary["flops"]
    assert sum(r["bytes_loaded"] for r in rows) == summary["bytes_loaded"]
    m = rows[0]
    assert m["cycles"] == 6200 and m["dyn_packets"] == 3035 and m["flops_matmul"] == 65536
    assert m["array_mac_ops"] == 32768
    assert m["unit_utilisation"]["systolic_array"] == pytest.approx(1024 / 6200)


def test_basic_fixture_stack_block(summary):
    st = summary["inference_stack"]
    ca = st["cycle_accurate"]
    assert ca["cycles"] == ca["upstream_reported_cycles"] == 36940
    assert sum(ca["cycle_breakdown"].values()) == 36940
    shares = ca["cycle_shares"]
    assert sum(v for k, v in shares.items() if k != "stall_hazard_waiting_on") == pytest.approx(1.0)
    assert sum(ca["instruction_mix_by_unit"].values()) == ca["issue"]["ops"] == 5666
    assert sum(f["cycles"] for f in ca["cycles_by_function"]) == 36940
    x = st["cross_checks"]
    assert x["packets_equal"] and x["ops_equal"] and x["flops_equal"] and x["layer_cycle_sum_equals_cycles"]
    assert st["accuracy"]["layers_passed"] == st["accuracy"]["layers_total"] == 9
    assert st["accuracy"]["bit_exact_functional_vs_cycle_all_layers"] is True
    assert st["accuracy"]["sb_matches_upstream_report"] is True


def test_provenance(summary):
    p = summary["provenance"]
    assert p["atalla_inference_sha"].startswith("0707ac4")
    assert p["atalla_kernels_sha"].startswith("760e389")
    assert p["compiler_sha"].startswith("4830deaa")
    assert p["functional_sim_sha"].startswith("d3bff9d")
    assert p["atalla_sim_sha"].startswith("42245aa")
    assert p["datasets_sha"].startswith("c660570")
    assert p["kernel_revision_in_manifest"] == p["atalla_kernels_sha"]
    assert len(p["elf_sha256"]) == 64 and p["compiler_opt_level"] == 2
    cfg = p["atalla_sim_config"]
    assert cfg["icache"]["size_bytes"] == cfg["icache"]["lines"] * cfg["icache"]["line_bytes"]
    assert cfg["icache"]["starts"] == "cold"
    assert cfg["dram_model"].startswith("fixed latency")
    for name in ("atalla_inference", "atalla_kernels", "compiler", "functional_sim", "atalla_sim"):
        assert p["repos"][name]["dirty"] is False


def test_missing_artifacts_give_nulls_not_errors(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    s = sb_ingest.summarize(raw, {})
    assert not [k for k in sb_ingest.HARNESS_SUMMARY_KEYS if k not in s]
    assert s["cycles"] is None and s["dyn_packets"] is None and s["layers"] == []
    assert s["strict_pass"] is None


def test_functional_only_run_has_no_cycles(tmp_path):
    raw = tmp_path / "raw"
    shutil.copytree(FIXTURE / "raw", raw)
    for name in ("atalla_sim_perf.json", "atalla_sim_profile.json", "numerical_report.json",
                 "sb_cycle_report.json"):
        (raw / name).unlink()
    attr = json.loads((raw / "sb_layer_attribution.json").read_text())
    del attr["cycle_accurate"]
    (raw / "sb_layer_attribution.json").write_text(json.dumps(attr))
    s = sb_ingest.summarize(raw, {})
    assert s["cycles"] is None and s["stalls"] is None
    assert s["dyn_packets"] == 16393
    assert s["layers"][0]["cycles"] is None and s["layers"][0]["dyn_packets"] == 3035
    assert s["layers"][0]["accuracy_source"] == "sb_functional_report.json"
    assert s["inference_stack"]["cycle_accurate"] is None


def test_schema_14_fields_of_the_legacy_two_backend_run(summary):
    assert summary["schema_version"] == "1.4" and summary["path"] == "elf"
    assert summary["target"] == "fsim+cycle" and summary["run_group"] is None and summary["cross_checks"] is None
    assert sorted(summary["target_metrics"]) == ["cycle", "fsim"]
    assert summary["target_metrics"]["cycle"]["cycles"] == 36940
    assert summary["target_metrics"]["fsim"]["dyn_packets"] == 16393
    assert summary["leg_status"] == "ran" and summary["opt_level"] == "O2"
    assert summary["program"]["kind"] == "elf" and summary["program"]["sha256"].startswith("07c162815f98")
    oc = summary["output_check"]
    assert (oc["verdict"], oc["nodes_total"], oc["nodes_passed"], oc["failing_nodes"]) == ("pass", 9, 9, [])
    tools = summary["tools"]
    assert tools["simulator"]["short_sha"] == "42245aa" and tools["kernels"]["short_sha"] == "760e389"
    assert "<stack>" not in json.dumps(tools) and '"path"' not in json.dumps(tools)


def test_functional_only_leg(tmp_path):
    """An elf-fsim leg: only the functional simulator's files are in raw/."""
    raw = tmp_path / "raw"
    shutil.copytree(FIXTURE / "raw", raw)
    for name in ("atalla_sim_perf.json", "atalla_sim_profile.json", "numerical_report.json",
                 "sb_cycle_report.json"):
        (raw / name).unlink()
    attr = json.loads((raw / "sb_layer_attribution.json").read_text())
    del attr["cycle_accurate"]
    (raw / "sb_layer_attribution.json").write_text(json.dumps(attr))
    meta = json.loads((raw / "sb_runner_meta.json").read_text())
    meta["backends"] = ["functional"]
    (raw / "sb_runner_meta.json").write_text(json.dumps(meta))
    s = sb_ingest.summarize(raw, {})
    assert s["target"] == "fsim" and list(s["target_metrics"]) == ["fsim"] and s["leg_status"] == "ran"
    assert s["cycles"] is None and s["stalls"] is None and "cycles" not in s["target_metrics"]["fsim"]
    assert s["dyn_packets"] == 16393 and s["retired_instructions"] == 5666
    assert s["output_check"]["verdict"] == "pass" and s["output_check"]["nodes_passed"] == 9
    assert s["tools"]["simulator"]["name"] == "atalla-functional-sim"


def test_cycle_only_leg(tmp_path):
    """An elf-cycle leg: no functional_perf.out, so every functional-sim-only field is null."""
    raw = tmp_path / "raw"
    shutil.copytree(FIXTURE / "raw", raw)
    for name in ("functional_perf.out", "sb_functional_report.json"):
        (raw / name).unlink()
    attr = json.loads((raw / "sb_layer_attribution.json").read_text())
    del attr["functional"]
    (raw / "sb_layer_attribution.json").write_text(json.dumps(attr))
    meta = json.loads((raw / "sb_runner_meta.json").read_text())
    meta["backends"] = ["cycle-accurate"]
    (raw / "sb_runner_meta.json").write_text(json.dumps(meta))
    s = sb_ingest.summarize(raw, {})
    assert s["target"] == "cycle" and list(s["target_metrics"]) == ["cycle"] and s["leg_status"] == "ran"
    assert s["cycles"] == 36940 and s["stalls"] == 13315
    for k in ("dyn_packets", "dyn_packets_non_nop", "retired_instructions", "bytes_loaded", "bytes_written",
              "bytes_total", "flops", "flops_matmul", "dyn_retired_sdma"):
        assert s[k] is None, k
    assert s["layers"][0]["cycles"] == 6200 and s["layers"][0]["dyn_packets"] is None
    assert s["output_check"]["verdict"] == "pass" and s["output_check"]["nodes_total"] == 9
    assert s["target_metrics"]["cycle"]["cycles_by_function"]
    assert s["tools"]["simulator"]["name"] == "atalla-sim" and "icache" in s["tools"]["simulator"]["config"]


def test_a_leg_whose_simulator_did_not_finish_is_failed(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "sb_runner_meta.json").write_text(json.dumps(
        {"backends": ["functional"], "errors": ["functional: Traceback\nModuleNotFoundError: No module named 'PIL'"]}))
    s = sb_ingest.summarize(raw, {})
    assert s["target"] == "fsim" and s["leg_status"] == "failed"
    assert "PIL" in s["leg_status_reason"] and s["output_check"]["verdict"] == "not_checked"
    assert s["output_check"]["reason"]


def test_invalid_attribution_is_dropped_and_noted(tmp_path):
    raw = tmp_path / "raw"
    shutil.copytree(FIXTURE / "raw", raw)
    attr = json.loads((raw / "sb_layer_attribution.json").read_text())
    attr["cycle_accurate"]["valid"] = False
    attr["cycle_accurate"]["reason"] = "entered 10 functions; graph_schedule.c has 9 calls"
    (raw / "sb_layer_attribution.json").write_text(json.dumps(attr))
    s = sb_ingest.summarize(raw, {})
    assert s["cycles"] == 36940                      # the total is still the simulator's
    assert all(r["cycles"] is None for r in s["layers"])
    assert any("attribution rejected" in n for n in s["notes"])


def test_failed_layer_is_reported(tmp_path):
    raw = tmp_path / "raw"
    shutil.copytree(FIXTURE / "raw", raw)
    rep = json.loads((raw / "numerical_report.json").read_text())
    rep["passed"] = False
    rep["results"][2].update(passed=False, max_abs=0.5)
    (raw / "numerical_report.json").write_text(json.dumps(rep))
    s = sb_ingest.summarize(raw, {})
    assert s["strict_pass"] is False
    assert "numerical_report:relu max_abs=0.5" in s["strict_fail_reasons"]
    assert s["layers"][2]["passed"] is False
    assert s["inference_stack"]["accuracy"]["layers_passed"] == 8


def test_layers_csv_and_reingest_cli(tmp_path, summary):
    run = tmp_path / "run"
    shutil.copytree(FIXTURE, run)
    assert sb_ingest.main([str(run)]) == 0
    again = json.loads((run / "summary.json").read_text())
    assert again == json.loads(json.dumps(summary))
    rows = list(csv.DictReader((run / "layers.csv").open()))
    assert len(rows) == 9 and rows[0]["shape"] == "1x32" and rows[0]["cycles"] == "6200"
    assert list(rows[0]) == sb_ingest.LAYER_CSV_COLUMNS


def test_a_report_that_compared_no_node_is_not_a_pass(tmp_path):
    """all([]) is True: an accuracy report with an empty result list must not become verdict pass."""
    raw = tmp_path / "raw"
    shutil.copytree(FIXTURE / "raw", raw)
    for name in ("functional_perf.out", "sb_functional_report.json", "numerical_report.json"):
        (raw / name).unlink()
    meta = json.loads((raw / "sb_runner_meta.json").read_text())
    meta["backends"] = ["cycle-accurate"]
    (raw / "sb_runner_meta.json").write_text(json.dumps(meta))
    rep = json.loads((raw / "sb_cycle_report.json").read_text())
    rep.update(results=[], passed=True)                 # what `passed=all(...)` gave for no binding
    (raw / "sb_cycle_report.json").write_text(json.dumps(rep))
    s = sb_ingest.summarize(raw, {})
    oc = s["output_check"]
    assert s["leg_status"] == "ran" and s["cycles"] == 36940         # the simulator did run
    assert oc["verdict"] == "not_checked" and oc["reason"] == "the accuracy report compared no node"
    assert (oc["nodes_total"], oc["nodes_passed"]) == (0, 0)
    # one report with rows that pass plus one empty report is not a pass either
    raw2 = tmp_path / "raw2"
    shutil.copytree(FIXTURE / "raw", raw2)
    up = json.loads((raw2 / "numerical_report.json").read_text())
    up.update(results=[], passed=True)
    (raw2 / "numerical_report.json").write_text(json.dumps(up))
    for name in ("functional_perf.out", "sb_functional_report.json"):
        (raw2 / name).unlink()
    (raw2 / "sb_runner_meta.json").write_text(json.dumps(meta))
    oc = sb_ingest.summarize(raw2, {})["output_check"]
    assert oc["verdict"] == "fail" and oc["reason"] == "a report used for the verdict compared no node"


def test_runner_errors_reach_the_leg_reason_even_when_the_simulator_ran(tmp_path):
    raw = tmp_path / "raw"
    shutil.copytree(FIXTURE / "raw", raw)
    meta = json.loads((raw / "sb_runner_meta.json").read_text())
    meta["errors"] = ["tensor dump cycle-accurate: Traceback (most recent call last):\n  File x\nKeyError: 'add_3'"]
    (raw / "sb_runner_meta.json").write_text(json.dumps(meta))
    s = sb_ingest.summarize(raw, {})
    assert s["leg_status"] == "ran" and s["leg_status_reason"] == "KeyError: 'add_3'"
    clean = sb_ingest.summarize(FIXTURE / "raw", {})
    assert clean["leg_status"] == "ran" and clean["leg_status_reason"] is None


def test_provenance_carries_no_absolute_path():
    root = "/srv/stack/atalla-inference"
    config = json.loads((FIXTURE / "config.json").read_text())
    config["repos"] = {
        "atalla_inference": {"path": root, "sha": "0" * 40, "dirty": False},
        "compiler": {"path": root + "/aihw-ppci-compiler", "sha": "1" * 40, "dirty": False},
        "atalla_sim": {"path": "/srv/elsewhere/atalla-sim", "sha": "2" * 40, "dirty": False},
        "atalla_models": {"path": "/srv/atalla-models", "sha": "3" * 40, "dirty": False},
        "datasets": {"path": None, "sha": None},
    }
    raw = FIXTURE / "raw"
    s = sb_ingest.summarize(raw, config)
    repos = s["provenance"]["repos"]
    assert repos["atalla_inference"]["path"] == "." and repos["compiler"]["path"] == "aihw-ppci-compiler"
    assert repos["atalla_sim"]["path"] == "atalla-sim" and repos["atalla_models"]["path"] == "atalla-models"
    assert repos["datasets"]["path"] is None and repos["compiler"]["sha"] == "1" * 40
    assert "/srv/" not in json.dumps(s["provenance"])
    assert sb_ingest._relative_to_inference(root + "/aihw-ppci-compiler/ppci/__init__.py", config["repos"]) \
        == "aihw-ppci-compiler/ppci/__init__.py"
    assert sb_ingest._relative_to_inference("/opt/venv/lib/ppci/__init__.py", config["repos"]) == "__init__.py"
    assert sb_ingest._relative_to_inference(None, config["repos"]) is None
