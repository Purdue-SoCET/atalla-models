from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from bench.harness import schema

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE = REPO_ROOT / "bench" / "inference" / "tests" / "fixtures" / "basic_run"


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _valid(**over):
    s = schema.blank_summary()
    fields = dict(path="elf", target="cycle", run_group="g", leg_status="ran", leg_status_reason=None,
                  opt_level="O2", program=schema.program_block("elf", "b", linked=True, count=1),
                  tools=schema.tools_block(), target_metrics=schema.target_metrics("cycle", cycles=5),
                  output_check=schema.output_check("pass", source="t"), cross_checks=[])
    fields.update(over)
    return schema.stamp(s, **fields)


def test_blank_summary_has_every_key_and_version_first():
    s = schema.blank_summary()
    assert next(iter(s)) == "schema_version" and s["schema_version"] == "1.4" == schema.SCHEMA_VERSION
    assert set(s) == set(schema.V13_KEYS) | set(schema.V14_KEYS)
    assert len(schema.V14_KEYS) == 11
    assert s["layers"] == [] and s["notes"] == [] and s["cycles"] is None
    keys = list(s)
    assert keys.index("provenance") < keys.index("path") < keys.index("cross_checks") < keys.index("notes")


def test_stamp_keeps_new_keys_between_provenance_and_notes():
    s = _valid()
    keys = list(s)
    assert keys[-1] == "notes" and keys[keys.index("provenance") + 1] == "path"
    assert schema.validate(s) == []


def test_validate_rejects_bad_enums_and_mismatched_metrics_key():
    assert schema.validate(_valid(path="onnx"))
    assert schema.validate(_valid(target="fpga"))
    assert schema.validate(_valid(leg_status="skipped"))
    assert schema.validate(_valid(leg_status="failed", leg_status_reason=None))
    assert any("target_metrics" in p for p in schema.validate(_valid(target="rtl")))   # key is "cycle"
    bad = _valid()
    bad["output_check"]["verdict"] = "maybe"
    assert schema.validate(bad)
    nc = _valid()
    nc["output_check"].update(verdict="not_checked", reason=None)
    assert any("reason" in p for p in schema.validate(nc))
    assert schema.validate(_valid(tools={**schema.tools_block(), "compiler": {"sha": "x", "where": "/abs/path"}}))
    assert schema.validate(_valid(run_group=None, cross_checks=[]))      # stand-alone run: cross_checks is null
    rtl = _valid(target="rtl", target_metrics=schema.target_metrics("rtl", cycles=7))
    assert schema.validate(rtl) == []
    rtl["cycles"] = 7                                                    # RTL cycles never go top-level
    assert schema.validate(rtl)


def test_not_checked_needs_a_reason():
    try:
        schema.output_check("not_checked", source="t")
    except ValueError:
        return
    raise AssertionError("output_check accepted not_checked without a reason")


def test_run_benchmark_summary_validates():
    rb = _load("run_benchmark", "bench/run_benchmark.py")
    s = rb.summarize({"kernel_metrics": [{"name": "n", "backend": "emulator"}], "verdict": "pass"},
                     {"git": {"compiler": {"sha": "b" * 40, "path": "/somewhere"}}})
    s["notes"] = []
    assert schema.validate(s) == []
    assert set(s) == set(schema.V13_KEYS) | set(schema.V14_KEYS)
    assert [k for k in s if k in schema.V13_KEYS and k != "notes"] == [k for k in schema.V13_KEYS if k != "notes"]
    assert rb.SUMMARY_SCHEMA_VERSION == schema.SCHEMA_VERSION
    failed = rb.summarize({}, {})
    failed["notes"] = []
    assert schema.validate(failed) == [] and failed["leg_status"] == "failed"


def test_sb_ingest_summaries_validate(tmp_path):
    import shutil
    sb = _load("sb_ingest", "bench/inference/sb_ingest.py")
    config = json.loads((FIXTURE / "config.json").read_text())
    both = sb.summarize(FIXTURE / "raw", config)
    # the one legacy combination: a stand-alone two-backend ELF run has two metric blocks
    assert both["target"] == "fsim+cycle" and sorted(both["target_metrics"]) == ["cycle", "fsim"]
    assert schema.validate(both) == []
    assert sb.HARNESS_SCHEMA_VERSION == schema.SCHEMA_VERSION
    assert set(schema.V14_KEYS) <= set(sb.HARNESS_SUMMARY_KEYS)
    # ... and nothing else may carry two blocks or call itself fsim+cycle inside a group
    grouped = json.loads(json.dumps(both))
    grouped.update(run_group="g", cross_checks=[])
    assert schema.validate(grouped)
    one = json.loads(json.dumps(both))
    one["target"] = "cycle"
    assert schema.validate(one)
    # single-backend raw directories (the legs of a group)
    raw = tmp_path / "raw"
    shutil.copytree(FIXTURE / "raw", raw)
    for name in ("functional_perf.out", "sb_functional_report.json"):
        (raw / name).unlink()
    meta = json.loads((raw / "sb_runner_meta.json").read_text())
    meta["backends"] = ["cycle-accurate"]
    (raw / "sb_runner_meta.json").write_text(json.dumps(meta))
    cyc = sb.summarize(raw, config)
    assert cyc["target"] == "cycle" and schema.validate(cyc) == []
    assert sb.summarize(tmp_path / "empty", {})["leg_status"] == "failed"
    assert schema.validate(sb.summarize(tmp_path / "empty", {})) == []


def test_no_filesystem_path_in_tools_or_provenance():
    s = schema.blank_summary()
    schema.stamp(s, path="elf", target="cycle", leg_status="ran",
                 program=schema.program_block("elf", "b", linked=True, count=1),
                 tools=schema.tools_block(), target_metrics=schema.target_metrics("cycle"),
                 output_check=schema.output_check("pass", source="t"))
    s["provenance"] = {"elf_sha256": "a" * 64, "repos": {"compiler": {"path": "aihw-ppci-compiler", "sha": "b" * 40}},
                       "ppci_imported_from": "aihw-ppci-compiler/ppci/__init__.py", "ratio": "3/4"}
    assert schema.validate(s) == []
    s["provenance"]["repos"]["compiler"]["path"] = "/srv/checkouts/aihw-ppci-compiler"
    s["provenance"]["ppci_imported_from"] = "~/x/ppci/__init__.py"
    problems = schema.validate(s)
    assert len(problems) == 2 and all("carries a filesystem path" in p for p in problems)
    assert "provenance.repos.compiler.path" in problems[0]
    s["provenance"] = {}
    s["tools"]["rtl"] = {"sha": None, "binary": "/rtl/obj_dir/Vsystem_tb"}
    assert any("tools.rtl carries a filesystem path" in p for p in schema.validate(s))
