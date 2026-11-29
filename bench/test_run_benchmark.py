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
        "total_emu_instructions_retired": 24, "aggregate_static_slot_efficiency": 0.3,
        "aggregate_dynamic_slot_efficiency": 0.3, "total_bytes_loaded": 128, "total_bytes_written": 64,
        "total_bytes_memory_traffic": 192, "total_flops": 100, "aggregate_arithmetic_intensity": 100 / 192,
        "emulated_layer_count": 2, "total_dyn_retired_scalar_alu": 7,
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
    assert s["cycles"] is None and s["stalls"] is None  # functional sim: never a number
    assert [r["dyn_packets"] for r in s["layers"]] == [12, 8]
    assert s["provenance"]["compiler_sha"] == "b" * 40
    json.dumps(s)  # must be JSON-serialisable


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
