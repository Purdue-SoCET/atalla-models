"""Summaries written before schema 1.4 do not record path and target: one rule infers
them (schema.infer_leg) and `list`, `compare` and the workbench all use it."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from bench.harness import compare, listing, schema

REPO_ROOT = Path(__file__).resolve().parents[3]
OLD_ELF = REPO_ROOT / "docs" / "baselines-inference-2026-11-29" / "basic__default__20261129-1634"


def test_infer_leg_rule():
    assert schema.infer_leg({"schema_version": "1.4", "path": "mlir", "target": "rtl"}) == ("mlir", "rtl", False)
    assert schema.infer_leg({"schema_version": "1.10", "path": "elf", "target": "cycle"}) == ("elf", "cycle", False)
    # FX runs of bench/run_benchmark.py before 1.4, with or without a version
    assert schema.infer_leg({"schema_version": "1.3", "dyn_packets": 5}) == ("fx", "fsim", True)
    assert schema.infer_leg({"dyn_packets": 5}) == ("fx", "fsim", True)
    # the ELF ingest is the only writer of inference_stack
    old = {"inference_stack": {}, "dyn_packets": 5}
    assert schema.infer_leg({**old, "cycles": 7}) == ("elf", "fsim+cycle", True)
    assert schema.infer_leg(old) == ("elf", "fsim", True)
    assert schema.infer_leg({"inference_stack": {}, "cycles": 7}) == ("elf", "cycle", True)
    assert schema.infer_leg({"schema_version": "junk", "path": "elf", "inference_stack": {}})[2] is True


def test_a_committed_pre_14_elf_run_is_not_listed_as_fx_on_fsim(tmp_path):
    s = json.loads((OLD_ELF / "summary.json").read_text())
    assert "path" not in s and "target" not in s and s["cycles"] == 36940        # what the file really holds
    assert schema.infer_leg(s) == ("elf", "fsim+cycle", True)
    root = tmp_path / "runs"
    (root / OLD_ELF.name).mkdir(parents=True)
    shutil.copy(OLD_ELF / "summary.json", root / OLD_ELF.name / "summary.json")
    fx = root / "basic__old__20261104-1458"
    fx.mkdir()
    (fx / "summary.json").write_text(json.dumps({"schema_version": "1.3", "model": "basic", "dyn_packets": 6342,
                                                 "final_cosine": 1.0, "verdict": "pass",
                                                 "provenance": {"functional_sim_sha": "d3bff9d" + "0" * 33}}))
    rows = {r["run_id"]: r for r in listing.list_runs(root)}
    elf = rows[OLD_ELF.name]
    assert (elf["path"], elf["target"], elf["path_inferred"], elf["cycles"]) == ("elf", "fsim+cycle", True, 36940)
    # the cycle number is atalla-sim's, so the SHA printed next to it is atalla-sim's
    assert elf["simulator_sha"] == s["provenance"]["atalla_sim_sha"][:7]
    assert rows[fx.name]["path"] == "fx" and rows[fx.name]["simulator_sha"] == "d3bff9d"
    # the filters follow the inferred labels
    assert [r["run_id"] for r in listing.list_runs(root, path="elf")] == [OLD_ELF.name]
    assert [r["run_id"] for r in listing.list_runs(root, path="fx")] == [fx.name]
    assert [r["run_id"] for r in listing.list_runs(root, target="cycle")] == [OLD_ELF.name]
    assert len(listing.list_runs(root, target="fsim")) == 2
    text = listing.render(listing.list_runs(root))
    assert "elf*  fsim+cycle" in text and "fx*   fsim" in text and listing.INFERRED_LEGEND in text
    # compare: the same labels, the mark, and a pair that is never named "None-None"
    data = compare.compare_dirs([root / OLD_ELF.name, fx])
    by = {r["run_id"]: r for r in data["legs"]}
    assert (by[OLD_ELF.name]["path"], by[OLD_ELF.name]["target"], by[OLD_ELF.name]["path_inferred"]) == \
        ("elf", "fsim+cycle", True)
    assert by[OLD_ELF.name]["program_sha256"] == s["provenance"]["elf_sha256"]
    assert [c["pair"] for c in data["cross_checks"]] == ["fsim-fsim+cycle"]           # never "None-None"
    assert "elf*" in compare.render_rows(data["legs"]) and listing.INFERRED_LEGEND in compare.render_rows(data["legs"])


def test_a_14_leg_is_not_marked(tmp_path):
    d = tmp_path / "g__elf-cycle"
    d.mkdir()
    s = schema.blank_summary()
    s.update(path="elf", target="cycle", cycles=5, run_group="g", leg_status="ran")
    (d / "summary.json").write_text(json.dumps(s))
    row = listing.row_of(d)
    assert (row["path"], row["target"], row["path_inferred"]) == ("elf", "cycle", False)
    assert "*" not in listing.render([row]) and listing.INFERRED_LEGEND not in listing.render([row])
