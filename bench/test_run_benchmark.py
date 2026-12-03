"""Pure-Python tests for bench/run_benchmark.py (no emulator, no submodules, no torch).

    python -m pytest bench/test_run_benchmark.py -q

They pin the summary.json contract documented in docs/benchmark_metrics.md
("summary.json schema"): the version key, the top-level field set, and the
rule that missing metrics become null instead of raising.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "bench") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "bench"))

import run_benchmark as rb  # noqa: E402

METRICS = {
    "model": "BasicModule",
    "validate_inputs": "chained",
    "strict_pass": True,
    "strict_fail_reasons": [],
    "elapsed_s": 1.5,
    "stats": {"emulated": 2, "numpy": 1, "passthrough": 1, "total": 4},
    "end_to_end": {"cos_sim": 1.0, "rel_l2_error": 0.0, "rel_max_abs_error": 0.0, "max_abs_error": 0.0},
    "aggregate_metrics": {
        "total_sched_packets": 10, "total_sched_slots_filled": 12, "total_emu_packets": 20,
        "total_emu_packets_non_nop": 15, "sched_packets_empty": 3,
        "total_emu_instructions_retired": 24, "aggregate_static_slot_efficiency": 0.3,
        "aggregate_dynamic_slot_efficiency": 0.3, "total_bytes_loaded": 128, "total_bytes_written": 64,
        "total_bytes_memory_traffic": 192, "total_flops": 100, "aggregate_arithmetic_intensity": 100 / 192,
        "emulated_layer_count": 2, "total_dyn_retired_scalar_alu": 7,
    },
    "packet_legality": {
        "schema": 1, "packetizer": "compiler", "checked": True, "images": 2, "images_checked": 2,
        "images_with_violations": 0, "rows_checked": 10, "violating_rows": 0, "per_rule": {},
        "examples": [], "rtl_legal": True,
        "checker": {"rule_fingerprint": "sha256:0", "fu_limits": {"ALU.S": 1}},
    },
    "kernel_metrics": [
        {"name": "matmul", "op": "matmul", "backend": "emulator", "shape": [1, 32], "cos_sim": 1.0,
         "flops_total": 60, "flops_matmul": 60, "packets_executed": 12, "instructions_executed": 14},
        {"name": "relu", "op": "relu", "backend": "emulator", "shape": [1, 32], "cos_sim": 1.0,
         "flops_total": 40, "flops_vector": 40, "packets": 8, "instructions": 10},
    ],
}
CONFIG = {
    "run_id": "basic__t__20261129-0000", "model": "basic", "tag": "t", "scale": None, "seed": 42,
    "seed_effective": 42, "extra_args": "--strict-end", "env": {"ATALLA_GEMM_SCHEDULE": "baseline"},
    "returncode": 0, "elapsed_s": 2.0, "timestamp_utc": "2026-11-29T00:00:00+00:00", "hostname": "h",
    "git": {"atalla_models": {"sha": "a" * 40, "branch": "main"}, "compiler": {"sha": "b" * 40},
            "functional_sim": {"sha": "c" * 40}},
    "versions": {"python": "3.11.6", "torch": "2.15.0", "numpy": "2.4.6"},
}


def test_schema_version_is_first_key_and_semver_like():
    s = rb.summarize(METRICS, CONFIG)
    assert next(iter(s)) == "schema_version"
    assert s["schema_version"] == rb.SUMMARY_SCHEMA_VERSION
    assert re.fullmatch(r"\d+\.\d+", s["schema_version"])


def test_summary_values_and_rollups():
    s = rb.summarize(METRICS, CONFIG)
    assert (s["coverage_emulated"], s["coverage_numpy"], s["coverage_passthrough"]) == (2, 1, 1)
    assert s["coverage_source"] == "metrics.stats"
    assert s["final_cosine"] == 1.0 and s["strict_pass"] is True
    assert s["flags"] == "--strict-end ATALLA_GEMM_SCHEDULE=baseline"
    assert s["flops_matmul"] == 60 and s["flops_vector"] == 40 and s["flops_scalar"] is None
    assert s["flops_per_dyn_packet"] == 5.0
    assert s["dyn_retired_scalar_alu"] == 7 and s["dyn_retired_sdma"] is None
    assert s["cycles"] is None and s["stalls"] is None  # functional-sim leg: never a number
    assert [r["dyn_packets"] for r in s["layers"]] == [12, 8]
    assert (s["dyn_packets"], s["dyn_packets_non_nop"], s["sched_packets_empty"]) == (20, 15, 3)
    assert s["provenance"]["compiler_sha"] == "b" * 40
    json.dumps(s)  # must be JSON-serialisable


def test_packet_legality_fields():
    s = rb.summarize(METRICS, CONFIG)
    assert s["packetizer"] == "compiler" and s["packet_rtl_legal"] is True
    assert (s["packet_rows_checked"], s["packet_violating_rows"], s["packet_rule_counts"]) == (10, 0, {})
    assert s["packet_legality"]["checker"]["rule_fingerprint"] == "sha256:0"
    legacy = {**METRICS, "packet_legality": {
        **METRICS["packet_legality"], "packetizer": "legacy", "violating_rows": 3,
        "per_rule": {"fu:ALU.S": 3}, "rtl_legal": False}}
    s = rb.summarize(legacy, CONFIG)
    assert s["packetizer"] == "legacy" and s["packet_rtl_legal"] is False
    assert s["packet_rule_counts"] == {"fu:ALU.S": 3}


def test_runs_without_a_legality_block_are_never_stamped_legal():
    """A metrics.json from before schema 1.2 (or a crashed run) has no legality block."""
    old = {k: v for k, v in METRICS.items() if k != "packet_legality"}
    s = rb.summarize(old, CONFIG)
    assert s["packetizer"] is None and s["packet_rtl_legal"] is None
    assert s["packet_violating_rows"] is None and s["packet_legality"] is None


def test_missing_metrics_become_null_not_errors():
    s = rb.summarize({}, {})
    assert s["schema_version"] == rb.SUMMARY_SCHEMA_VERSION
    assert s["final_cosine"] is None and s["sched_packets"] is None and s["layers"] == []
    assert s["coverage_source"] == "kernel_metrics.backend"
    assert s["flops_per_dyn_packet"] is None


def test_documented_fields_match_summary_keys():
    """Every top-level key that summarize() writes is in the docs field table, and vice versa."""
    doc = (REPO_ROOT / "docs" / "benchmark_metrics.md").read_text()
    m = re.search(r"<!-- summary-schema-begin -->(.*?)<!-- summary-schema-end -->", doc, re.S)
    assert m, "field table markers missing from docs/benchmark_metrics.md"
    documented = set()
    for line in m.group(1).splitlines():
        cells = [c.strip() for c in line.split("|")]
        if len(cells) > 2 and cells[1].startswith("`"):
            for name in re.findall(r"`([^`]+)`", cells[1]):
                if "<c>" in name:
                    documented.update(name.replace("<c>", c) for c in rb.RETIRED_CLASSES)
                else:
                    documented.add(name)
    written = set(rb.summarize(METRICS, CONFIG)) | {"notes"}  # main() appends "notes" after summarize()
    assert documented == written, (sorted(documented - written), sorted(written - documented))


def test_schema_14_fields_for_a_standalone_fx_run():
    cfg = {**CONFIG, "opt_level": "O0",
           "program": {"images": [{"name": "matmul", "sha256": "0" * 64, "bytes": 10}], "sha256": "1" * 64, "bytes": 10}}
    s = rb.summarize(METRICS, cfg)
    assert (s["path"], s["target"], s["run_group"], s["cross_checks"]) == ("fx", "fsim", None, None)
    assert s["leg_status"] == "ran" and s["leg_status_reason"] is None and s["opt_level"] == "O0"
    assert s["program"] == {"kind": "fx-node-images", "builder": "atalla-graph/run_graph.py --mode validate",
                            "linked": False, "count": 1, "sha256": "1" * 64, "bytes": 10}
    assert list(s["target_metrics"]) == ["fsim"] and s["target_metrics"]["fsim"]["dyn_packets"] == 20
    assert s["tools"]["compiler"]["sha"] == "b" * 40 and s["tools"]["rtl"] is None
    assert '"path"' not in json.dumps(s["tools"])        # no filesystem paths in the tools block
    assert s["output_check"]["verdict"] == "not_checked" and s["output_check"]["reason"]  # METRICS has no verdict
    assert rb.summarize({**METRICS, "verdict": "pass"}, cfg)["output_check"]["verdict"] == "pass"
    assert rb.summarize({**METRICS, "verdict": "fail", "strict_fail_reasons": ["cos"]}, cfg)["output_check"] \
        ["verdict"] == "fail"
    keys = list(s)
    assert keys.index("provenance") < keys.index("path") < keys.index("cross_checks")
    # a run that produced no metrics is a failed leg, with the reason
    f = rb.summarize({}, {})
    assert f["leg_status"] == "failed" and f["leg_status_reason"] and f["output_check"]["verdict"] == "not_checked"


def test_provenance_is_null_for_a_directory_that_is_not_its_own_checkout(tmp_path):
    """`git -C <empty submodule dir>` would report the parent repo's commit; record null instead."""
    inside = REPO_ROOT / "bench"                       # inside the repo, not a top level
    (tmp_path / "atalla_cc").mkdir()
    (tmp_path / "src").mkdir()
    old = dict(rb.SUBMODULES)
    try:
        rb.SUBMODULES["compiler"] = inside
        prov = rb.git_provenance({})
        assert prov["compiler"]["sha"] is None and prov["compiler"]["dirty"] is None
        assert prov["atalla_models"]["sha"]             # the repo root itself is a top level
        # an env override that points at a real compiler / simulator directory wins over the submodule
        dirs = rb.effective_dirs({"ATALLA_COMPILER_PATH": str(tmp_path), "ATALLA_SIM_PATH": str(tmp_path)})
        assert dirs["compiler"] == tmp_path and dirs["functional_sim"] == tmp_path
        assert rb.git_provenance({"ATALLA_COMPILER_PATH": str(tmp_path)})["compiler"]["sha"] is None
    finally:
        rb.SUBMODULES.clear()
        rb.SUBMODULES.update(old)


def test_only_a_strict_pass_is_an_output_check_pass():
    """run_graph's four outcomes -> output_check. The check names the strict thresholds, so a
    relaxed pass (only final cosine > 0.95 held) is a fail with that reason, never a pass."""
    cfg = {**CONFIG, "opt_level": "O0"}
    why = ["rel_l2 0.04 > 0.02", "cos 0.9981 < 0.999"]

    def check(verdict, **extra):
        s = rb.summarize({**METRICS, "verdict": verdict, **extra}, cfg)
        return s["verdict"], s["output_check"]

    top, oc = check("pass")
    assert (top, oc["verdict"], oc["reason"]) == ("pass", "pass", None)

    top, oc = check("fail", strict_pass=False, strict_fail_reasons=why)
    assert (top, oc["verdict"]) == ("fail", "fail")
    assert oc["reason"] == "strict thresholds missed: rel_l2 0.04 > 0.02; cos 0.9981 < 0.999"

    top, oc = check("relaxed_pass", strict_pass=False, strict_fail_reasons=why)
    assert top == "relaxed_pass"                      # run_graph's own word is kept at the top level
    assert oc["verdict"] == "fail"                    # ... and never becomes a pass of the strict check
    assert "strict thresholds missed: rel_l2 0.04 > 0.02" in oc["reason"]
    assert "only the relaxed gate (final cosine > 0.95) passed" in oc["reason"]
    assert "cos >= 0.999" in oc["method"]             # the method text and the verdict now agree

    for unknown in ("PASS", "ok", "maybe", 1):
        top, oc = check(unknown)
        assert oc["verdict"] == "not_checked" and "unknown run_graph verdict" in oc["reason"]
        assert repr(unknown) in oc["reason"]

    assert rb.output_verdict("relaxed_pass", [])["verdict"] == "fail"
    assert "no reason recorded" in rb.output_verdict("fail", None)["reason"]
    # every case still validates as schema 1.4
    from bench.harness import schema
    for v in ("pass", "fail", "relaxed_pass", "weird", None):
        s = rb.summarize({**METRICS, "verdict": v}, cfg)
        s["notes"] = []
        assert schema.validate(s) == [], v


def test_toolchain_comes_from_env_then_submodule_then_harness_config(tmp_path):
    comp, sim = tmp_path / "comp", tmp_path / "sim"
    (comp / "atalla_cc").mkdir(parents=True)
    (sim / "src").mkdir(parents=True)
    old = dict(rb.SUBMODULES)
    try:
        rb.SUBMODULES["compiler"] = tmp_path / "empty-compiler"       # submodules not initialised
        rb.SUBMODULES["functional_sim"] = tmp_path / "empty-sim"
        # nothing anywhere: both are named, with what to do about it
        env, notes, missing = rb.toolchain_env({}, config_file="/dev/null")
        assert missing == ["compiler", "functional_sim"]
        msg = rb.toolchain_error(missing)
        assert "git submodule update --init" in msg and "ATALLA_COMPILER_PATH" in msg and "ATALLA_SIM_PATH" in msg
        assert "bench/harness.local.toml" in msg
        # the environment wins and needs no config
        env, notes, missing = rb.toolchain_env({"ATALLA_COMPILER_PATH": str(comp), "ATALLA_SIM_PATH": str(sim)},
                                               config_file="/dev/null")
        assert missing == [] and notes == [] and env["ATALLA_COMPILER_PATH"] == str(comp)
        # the harness config fills what is missing, and the run notes that it did
        cfg = tmp_path / "h.toml"
        cfg.write_text(f'[checkouts]\ncompiler = "{comp}"\nfunctional_sim = "{sim}"\n')
        env, notes, missing = rb.toolchain_env({}, config_file=cfg)
        assert missing == [] and env["ATALLA_COMPILER_PATH"] == str(comp) and env["ATALLA_SIM_PATH"] == str(sim)
        assert len(notes) == 2 and all("from the harness config (h.toml)" in n for n in notes)
        # a config that points at something that is not a compiler does not count
        cfg.write_text(f'[checkouts]\ncompiler = "{tmp_path}"\nfunctional_sim = "{sim}"\n')
        assert rb.toolchain_env({}, config_file=cfg)[2] == ["compiler"]
        # a populated submodule needs neither
        rb.SUBMODULES["compiler"], rb.SUBMODULES["functional_sim"] = comp, sim
        assert rb.toolchain_env({}, config_file="/dev/null") == ({}, [], [])
    finally:
        rb.SUBMODULES.clear()
        rb.SUBMODULES.update(old)


def test_main_stops_with_exit_2_and_creates_nothing_without_a_toolchain(tmp_path, capsys, monkeypatch):
    old = dict(rb.SUBMODULES)
    try:
        rb.SUBMODULES["compiler"] = tmp_path / "empty-compiler"
        rb.SUBMODULES["functional_sim"] = tmp_path / "empty-sim"
        monkeypatch.setenv("ATALLA_BENCH_CONFIG", "/dev/null")
        monkeypatch.delenv("ATALLA_COMPILER_PATH", raising=False)
        monkeypatch.delenv("ATALLA_SIM_PATH", raising=False)
        rc = rb.main(["--model", "basic", "--run-dir", str(tmp_path / "run")])
        assert rc == 2 and not (tmp_path / "run").exists()
        err = capsys.readouterr().err
        assert "cannot run" in err and "submodules not initialised" in err
    finally:
        rb.SUBMODULES.clear()
        rb.SUBMODULES.update(old)
