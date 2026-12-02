from __future__ import annotations

import json

from bench.harness import compare, orchestrator as orch, schema, tensors as T, util

from harness_fakes import FakeTarget, spec_for


def tensors(values, dram=True, sha="a" * 64):
    ts = []
    for node, vals in values.items():
        t = {"node": node, "operation": "op", "address": 0x80000, "shape": [len(vals)], "bf16": list(vals)}
        if dram:
            t["dram_bf16"] = list(vals) + [0, 0]
        ts.append(t)
    return T.tensor_file(sha, "flat-bf16", "test", ts)


def leg(tmp_path, name, target, *, sha="a" * 64, cycles=None, tfile=None, path="elf", status="ran"):
    d = tmp_path / name
    d.mkdir()
    s = schema.blank_summary()
    s.update(run_id=name, cycles=cycles if target == "cycle" else None)
    schema.stamp(s, path=path, target=target, run_group="g", leg_status=status,
                 leg_status_reason=None if status == "ran" else "stopped", opt_level="O2",
                 program=schema.program_block("elf", "b", linked=True, count=1, sha256=sha),
                 tools=schema.tools_block(),
                 target_metrics=schema.target_metrics(target, **({"cycles": cycles} if target != "fsim" else {})),
                 output_check=schema.output_check("pass", source="t"), cross_checks=[])
    util.write_json(d / "summary.json", s)
    if tfile is not None:
        util.write_json(d / "tensors.json", tfile)
    return compare.load_leg(d)


def test_equal_tensors_pass_with_cycle_delta_and_ratio(tmp_path):
    a = leg(tmp_path, "c", "cycle", cycles=36940, tfile=tensors({"x": [1, 2], "y": [3]}))
    b = leg(tmp_path, "r", "rtl", cycles=40823, tfile=tensors({"x": [1, 2], "y": [3]}))
    rec = compare.cross_check(a, b, "cycle-rtl")
    assert rec["verdict"] == "pass" and rec["program_equal"] is True and rec["reason"] is None
    assert rec["values"] == {**rec["values"], "tensors_compared": 2, "tensors_equal": 2, "equal": True,
                             "first_mismatch": None}
    assert rec["cycles"] == {"a": 36940, "b": 40823, "delta": 3883, "ratio": round(40823 / 36940, 6)}
    assert rec["legs"] == ["c", "r"] and rec["pair"] == "cycle-rtl"
    assert "1.105" in compare.render_cross_checks([rec]) and "3,883" in compare.render_cross_checks([rec])


def test_mismatch_reports_the_first_differing_element(tmp_path):
    a = leg(tmp_path, "f", "fsim", tfile=tensors({"x": [1, 2, 3], "y": [7]}))
    b = leg(tmp_path, "c", "cycle", cycles=10, tfile=tensors({"x": [1, 9, 3], "y": [8]}))
    rec = compare.cross_check(a, b, "fsim-cycle")
    assert rec["verdict"] == "fail" and rec["values"]["equal"] is False
    assert rec["values"]["tensors_compared"] == 2 and rec["values"]["tensors_equal"] == 0
    assert rec["values"]["first_mismatch"] == {"node": "x", "index": 1, "a": 2, "b": 9}
    assert "x" in rec["reason"]
    # the cycle count is informational: equal values with a very different count still pass
    c = leg(tmp_path, "c2", "cycle", cycles=10_000, tfile=tensors({"x": [1, 2, 3], "y": [7]}))
    assert compare.cross_check(a, c, "fsim-cycle")["verdict"] == "pass"


def test_raw_dram_halfwords_decide_when_both_legs_have_them(tmp_path):
    ta, tb = tensors({"x": [1, 2]}), tensors({"x": [1, 2]})
    tb["tensors"][0]["dram_bf16"][-1] = 5                       # padding differs: logical values equal
    a = leg(tmp_path, "c", "cycle", cycles=1, tfile=ta)
    b = leg(tmp_path, "r", "rtl", cycles=2, tfile=tb)
    assert compare.cross_check(a, b)["verdict"] == "fail"
    c = leg(tmp_path, "f", "fsim", tfile=tensors({"x": [1, 2]}, dram=False))   # no raw region: logical compare
    assert compare.cross_check(c, b)["verdict"] == "pass"


def test_different_programs_are_not_value_compared(tmp_path, capsys):
    a = leg(tmp_path, "fx", "fsim", sha="1" * 64, path="fx", tfile=tensors({"x": [1]}))
    b = leg(tmp_path, "elf", "cycle", sha="2" * 64, cycles=5, tfile=tensors({"x": [1]}))
    rec = compare.cross_check(a, b)
    assert rec["verdict"] == "not_comparable" and rec["program_equal"] is False and rec["values"] is None
    assert rec["reason"] == "different programs; bit equality not expected"
    assert compare.main_compare([str(a["dir"]), str(b["dir"])], tmp_path) == 0
    out = capsys.readouterr().out
    assert "different programs; bit equality not expected" in out and "fx" in out and "elf" in out
    assert compare.main_compare([str(a["dir"]), str(b["dir"])], tmp_path, strict=True) == 4


def test_missing_tensors_are_not_comparable_with_the_reason(tmp_path):
    a = leg(tmp_path, "f", "fsim", path="fx", tfile=None)
    b = leg(tmp_path, "c", "cycle", path="fx", cycles=20979, tfile=None)
    rec = compare.cross_check(a, b, "fsim-cycle")
    assert rec["verdict"] == "not_comparable" and rec["program_equal"] is True and rec["values"] is None
    assert "not read back from atalla-sim for FX" in rec["reason"]
    assert rec["cycles"] == {"a": None, "b": 20979, "delta": None, "ratio": None}
    failed = leg(tmp_path, "x", "rtl", status="failed", tfile=tensors({"x": [1]}))
    assert "did not run" in compare.cross_check(b, failed)["reason"]


def test_group_cross_checks_are_opt_in_and_copied_into_the_legs(cfg, make_registry, tmp_path):
    t = tensors({"x": [1, 2]})
    reg = make_registry(cycle=FakeTarget("cycle", tensors=t, cycles=100),
                        rtl=FakeTarget("rtl", tensors=t, cycles=110))
    root = tmp_path / "runs"
    code, group = orch.run_group(spec_for(("cycle", "rtl")), cfg, out_root=root, registry=reg,
                                 echo=lambda *_: None)
    assert code == 0 and group["cross_checks"] == []            # not requested: nothing is compared
    for l in group["legs"]:
        assert json.loads((root / l["run_id"] / "summary.json").read_text())["cross_checks"] == []
    lines = []
    code, group = orch.run_group(spec_for(("cycle", "rtl")), cfg, out_root=root, registry=reg,
                                 pairs=["cycle-rtl"], echo=lines.append)
    assert code == 0 and [c["verdict"] for c in group["cross_checks"]] == ["pass"]
    for l in group["legs"]:
        s = json.loads((root / l["run_id"] / "summary.json").read_text())
        assert s["cross_checks"] == group["cross_checks"] and schema.validate(s) == []
    assert "cycle-rtl" in "\n".join(lines)
    # a failing cross-check makes the run exit 1
    bad = tensors({"x": [1, 3]})
    reg = make_registry(cycle=FakeTarget("cycle", tensors=t), rtl=FakeTarget("rtl", tensors=bad))
    code, group = orch.run_group(spec_for(("cycle", "rtl")), cfg, out_root=root, registry=reg,
                                 pairs=["cycle-rtl"], echo=lambda *_: None)
    assert code == 1 and group["cross_checks"][0]["verdict"] == "fail"
    # a requested pair whose leg is unsupported is not_comparable, and does not fail the run by itself
    reg = make_registry(cycle=FakeTarget("cycle", tensors=t),
                        rtl=FakeTarget("rtl", level="unsupported", available=False, reason="no rtl"))
    code, group = orch.run_group(spec_for(("cycle", "rtl")), cfg, out_root=root, registry=reg,
                                 pairs=["cycle-rtl"], allow_unsupported=True, echo=lambda *_: None)
    assert code == 0 and group["cross_checks"][0]["verdict"] == "not_comparable"
    # compare / verify on the stored group
    data = compare.compare_group(root / group["group_id"])
    assert len(data["legs"]) == 1 and data["cross_checks"] == []
