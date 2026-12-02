"""The xlsx collectors must skip legs that are not FX on the functional simulator.

A cycle or RTL leg has no final cosine; before the guard one such summary under
docs/baselines broke `tracker_export.py --rebuild` (it formats final_cosine with :.6f).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("openpyxl")

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench import build_workbook, tracker_export  # noqa: E402
from bench.harness import schema  # noqa: E402


def _baselines(tmp_path) -> Path:
    base = tmp_path / "baselines"
    old = base / "basic__old__20261104-1458"                    # schema 1.3 FX run: no path/target keys
    old.mkdir(parents=True)
    (old / "summary.json").write_text(json.dumps(
        {"schema_version": "1.3", "run_id": old.name, "model": "basic", "final_cosine": 1.0, "rel_l2": 0.0,
         "layers": [], "timestamp_utc": "2026-11-04T14:58:00+00:00"}))
    fx = base / "basic__g__20261202-1900__fx-fsim"
    fx.mkdir()
    (fx / "summary.json").write_text(json.dumps(
        {"schema_version": "1.4", "run_id": fx.name, "model": "basic", "final_cosine": 1.0, "rel_l2": 0.0,
         "path": "fx", "target": "fsim", "layers": [], "timestamp_utc": "2026-12-02T19:00:00+00:00"}))
    cyc = base / "basic__g__20261202-1900__elf-cycle"
    cyc.mkdir()
    s = schema.blank_summary()                                   # final_cosine is null
    s.update(run_id=cyc.name, model="basic", cycles=36940, path="elf", target="cycle",
             timestamp_utc="2026-12-02T19:00:00+00:00")
    (cyc / "summary.json").write_text(json.dumps(s))
    (base / "basic__g__20261202-1900").mkdir()                   # the group directory: no summary.json
    return base


def test_tracker_export_skips_non_fx_fsim_legs(tmp_path, capsys):
    base = _baselines(tmp_path)
    dirs = tracker_export.list_run_dirs(base)
    assert [d.name for d in dirs] == ["basic__old__20261104-1458", "basic__g__20261202-1900__fx-fsim"]
    assert "skipped 1 non-FX/fsim legs" in capsys.readouterr().out
    with pytest.raises(ValueError):
        tracker_export.export_run(base / "basic__g__20261202-1900__elf-cycle", tmp_path / "x.xlsx")
    assert tracker_export.is_fx_fsim({"final_cosine": 1.0}) and not tracker_export.is_fx_fsim({"target": "rtl"})


def test_tracker_rebuild_survives_a_cycle_leg_passed_explicitly(tmp_path):
    base = _baselines(tmp_path)
    if not tracker_export.TEMPLATE.exists():
        pytest.skip("tracker template not in this checkout")
    out = tracker_export.rebuild_tracker([p for p in base.iterdir() if (p / "summary.json").exists()],
                                         tmp_path / "tracker.xlsx")
    assert out.exists()


def test_build_workbook_skips_non_fx_fsim_legs(tmp_path, capsys):
    base = _baselines(tmp_path)
    runs = build_workbook.load_runs(base)
    assert sorted(r["summary"]["run_id"] for r in runs) == ["basic__g__20261202-1900__fx-fsim",
                                                            "basic__old__20261104-1458"]
    assert "skipped 1 non-FX/fsim legs" in capsys.readouterr().out
