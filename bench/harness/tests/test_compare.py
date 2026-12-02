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


def leg(tmp_path, name, target, *, sha="a" * 64, cycles=None, tfile=None, path="elf", status="ran", group="g"):
    d = tmp_path / name
    d.mkdir()
    s = schema.blank_summary()
    s.update(run_id=name, cycles=cycles if target == "cycle" else None)
    schema.stamp(s, path=path, target=target, run_group=group, leg_status=status,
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
    # a requested pair whose leg is unsupported is not_comparable: exit 3 for the refused target ...
    reg = make_registry(cycle=FakeTarget("cycle", tensors=t),
                        rtl=FakeTarget("rtl", level="unsupported", available=False, reason="no rtl"))
    code, group = orch.run_group(spec_for(("cycle", "rtl")), cfg, out_root=root, registry=reg,
                                 pairs=["cycle-rtl"], echo=lambda *_: None)
    assert code == 3 and group["cross_checks"][0]["verdict"] == "not_comparable"
    # ... and only --allow-unsupported turns that into 0; the record still says nothing was compared
    lines = []
    code, group = orch.run_group(spec_for(("cycle", "rtl")), cfg, out_root=root, registry=reg,
                                 pairs=["cycle-rtl"], allow_unsupported=True, echo=lines.append)
    assert code == 0 and group["cross_checks"][0]["verdict"] == "not_comparable"
    assert "cross-check requested but not performed: cycle-rtl" in lines[-1]
    # compare / verify on the stored group
    data = compare.compare_group(root / group["group_id"])
    assert len(data["legs"]) == 1 and data["cross_checks"] == []


def test_a_requested_cross_check_that_compared_nothing_exits_4(cfg, make_registry, tmp_path):
    """Both legs ran, but neither recorded tensors: exit 0 would read as "cross-verified"."""
    root = tmp_path / "runs"
    reg = make_registry(cycle=FakeTarget("cycle", cycles=100), rtl=FakeTarget("rtl", cycles=110))
    lines = []
    code, group = orch.run_group(spec_for(("cycle", "rtl")), cfg, out_root=root, registry=reg,
                                 pairs=["cycle-rtl"], echo=lines.append)
    assert code == 4 == orch.EXIT_NOT_COMPARED and group["exit_code"] == 4 and group["status"] == "done"
    assert [c["verdict"] for c in group["cross_checks"]] == ["not_comparable"]
    assert "exit code 4" in lines[-1] and "cross-check requested but not performed: cycle-rtl" in lines[-1]
    code, group = orch.run_group(spec_for(("cycle", "rtl")), cfg, out_root=root, registry=reg,
                                 pairs=["cycle-rtl"], allow_unsupported=True, echo=lambda *_: None)
    assert code == 0 and group["cross_checks"][0]["verdict"] == "not_comparable"
    # without a request there is nothing to miss: exit 0, and the line says no cross-check was requested
    lines = []
    code, group = orch.run_group(spec_for(("cycle", "rtl")), cfg, out_root=root, registry=reg, echo=lines.append)
    assert code == 0 and "no cross-check requested" in lines[-1]
    # a failing verdict outranks it; a failed leg outranks both
    reg = make_registry(cycle=FakeTarget("cycle", verdict="fail"), rtl=FakeTarget("rtl"))
    assert orch.run_group(spec_for(("cycle", "rtl")), cfg, out_root=root, registry=reg, pairs=["cycle-rtl"],
                          echo=lambda *_: None)[0] == 1
    reg = make_registry(cycle=FakeTarget("cycle", crash=True), rtl=FakeTarget("rtl"))
    assert orch.run_group(spec_for(("cycle", "rtl")), cfg, out_root=root, registry=reg, pairs=["cycle-rtl"],
                          echo=lambda *_: None)[0] == 5


def test_a_pass_never_rests_on_a_subset_of_the_tensors(tmp_path):
    a = leg(tmp_path, "c", "cycle", cycles=1, tfile=tensors({"x": [1, 2], "y": [3], "z": [4]}))
    b = leg(tmp_path, "r", "rtl", cycles=2, tfile=tensors({"x": [1, 2]}))          # 1 of 3 in common, equal
    rec = compare.cross_check(a, b, "cycle-rtl")
    v = rec["values"]
    assert rec["verdict"] == "fail" and v["equal"] is False
    assert (v["tensors_compared"], v["tensors_equal"]) == (1, 1)
    assert v["only_in_a"] == ["y", "z"] and v["only_in_b"] == []
    assert "tensor sets differ" in rec["reason"] and "y, z" in rec["reason"]
    c = leg(tmp_path, "f", "fsim", tfile=tensors({"x": [1, 2], "w": [9]}))
    v = compare.cross_check(c, b, "fsim-rtl")["values"]
    assert v["only_in_a"] == ["w"] and v["only_in_b"] == [] and v["equal"] is False
    # no tensor in common at all: nothing was compared
    d = leg(tmp_path, "d", "cycle", cycles=1, tfile=tensors({"q": [1]}))
    rec = compare.cross_check(d, b, "cycle-rtl")
    assert rec["verdict"] == "not_comparable" and "no tensor in common" in rec["reason"]


def test_unknown_bytes_and_self_inconsistent_files_fail_the_cross_check(tmp_path):
    good = tensors({"x": [1, 2]})
    xs = tensors({"x": [1, 2]})
    xs["tensors"][0]["unknown_bytes"] = 2                      # an RTL dump with 'x' digits in the region
    a = leg(tmp_path, "c", "cycle", cycles=1, tfile=good)
    b = leg(tmp_path, "r", "rtl", cycles=2, tfile=xs)
    rec = compare.cross_check(a, b, "cycle-rtl")
    assert rec["verdict"] == "fail" and rec["values"]["unknown_value_nodes"] == ["x"] and "unknown 'x' bytes" in rec["reason"]
    # logical values edited without touching the raw region: the raw regions still compare equal,
    # but the file contradicts itself, so the pair fails and names the leg
    edited = tensors({"x": [1, 2]})
    edited["tensors"][0]["bf16"] = [1, 7]
    e = leg(tmp_path, "e", "rtl", cycles=2, tfile=edited)
    rec = compare.cross_check(a, e, "cycle-rtl")
    assert rec["verdict"] == "fail" and rec["values"]["inconsistent"] == {"e": ["x"]}
    assert "contradict the raw DRAM region" in rec["reason"]


def test_pair_column_is_padded_for_any_pair_name():
    rec = {"pair": "cycle-cycle", "legs": ["a", "b"], "program_equal": True, "verdict": "pass", "reason": None,
           "values": {"tensors_equal": 9, "tensors_compared": 9}, "cycles": None}
    text = compare.render_cross_checks([rec, {**rec, "pair": "fsim-rtl"}])
    assert "cycle-cycle  equal" in text and "fsim-rtl     equal" in text and "cycle-cycleequal" not in text


def write_group(root, gid, run_ids, reference=None):
    (root / gid).mkdir(parents=True, exist_ok=True)
    art = {"kind": "elf", "sha256": "a" * 64}
    if reference is not None:
        util.write_json(root / gid / "ref.json", reference)
        art["reference"] = "ref.json"
    util.write_json(root / gid / "group.json", {
        "schema": "atalla-bench-group/1", "group_id": gid, "artifact": art, "cross_checks": [],
        "legs": [{"target": t, "run_id": rid, "status": "ran"} for t, rid in run_ids]})


def test_verify_says_what_it_recomputed_and_exits_4_when_nothing_was_checked(tmp_path, capsys):
    from bench.harness import verify
    one, two = T.float_to_bits(1.0), T.float_to_bits(2.0)
    ref = tensors({"x": [one, two]}, dram=False)
    # group g: both legs have tensors and there is a reference -> recomputed
    a = leg(tmp_path, "g__elf-cycle", "cycle", cycles=5, tfile=tensors({"x": [one, two]}))
    b = leg(tmp_path, "g__elf-rtl", "rtl", cycles=6, tfile=tensors({"x": [one, two]}))
    write_group(tmp_path, "g", [("cycle", a["run_id"]), ("rtl", b["run_id"])], reference=ref)
    data = verify.verify_dir(tmp_path / "g", all_pairs=True)
    assert [r["recomputed"] for r in data["legs"]] == [True, True] and data["exit_code"] == 0
    assert [c["verdict"] for c in data["cross_checks"]] == ["pass"]
    assert verify.main_verify("g", tmp_path, all_pairs=True) == 0
    assert "tolerance vs PyTorch" in capsys.readouterr().out
    # group h: legs without tensors -> only the stored verdict can be shown: exit 4, even though it says "pass"
    c = leg(tmp_path, "h__fx-fsim", "fsim", path="fx", group="h")
    d = leg(tmp_path, "h__fx-cycle", "cycle", path="fx", cycles=7, group="h")
    write_group(tmp_path, "h", [("fsim", c["run_id"]), ("cycle", d["run_id"])])
    data = verify.verify_dir(tmp_path / "h")
    assert [r["recomputed"] for r in data["legs"]] == [False, False] and [r["verdict"] for r in data["legs"]] == ["pass", "pass"]
    assert data["exit_code"] == 4 and "nothing was re-evaluated" in data["note"]
    assert all("stored verdict, not re-evaluated" in r["source"] for r in data["legs"])
    # a requested pair that cannot be compared is exit 4 as well, for --targets and for --pair
    assert verify.verify_dir(tmp_path / "h", all_pairs=True)["exit_code"] == 4
    data = verify.verify_dir(tmp_path / "h", pairs=["fsim-cycle"])
    assert data["exit_code"] == 4 and data["cross_checks"][0]["verdict"] == "not_comparable"
    assert verify.main_verify("h", tmp_path, pairs=["fsim-cycle"]) == 4
    # a recomputed leg plus a pair that compared nothing: still 4 (the request was not met)
    e = leg(tmp_path, "g__elf-fsim", "fsim")
    write_group(tmp_path, "g", [("cycle", a["run_id"]), ("rtl", b["run_id"]), ("fsim", e["run_id"])], reference=ref)
    assert verify.verify_dir(tmp_path / "g", pairs=["fsim-cycle"])["exit_code"] == 4
    assert verify.verify_dir(tmp_path / "g", pairs=["cycle-rtl"])["exit_code"] == 0
    # a failing recomputation is exit 1 whatever else happened
    bad = tensors({"x": [one, T.float_to_bits(9.0)]})
    util.write_json(tmp_path / "g__elf-rtl" / "tensors.json", bad)
    data = verify.verify_dir(tmp_path / "g", pairs=["cycle-rtl"])
    assert data["exit_code"] == 1 and data["legs"][1]["verdict"] == "fail" and data["cross_checks"][0]["verdict"] == "fail"
    # verify catches a tensor file whose logical values were edited away from its raw region
    edited = tensors({"x": [one, two]})
    edited["tensors"][0]["dram_bf16"][1] = T.float_to_bits(2.5)
    util.write_json(tmp_path / "g__elf-rtl" / "tensors.json", edited)
    row = verify.verify_dir(tmp_path / "g")["legs"][1]
    assert row["verdict"] == "fail" and "contradict the raw DRAM region" in row["source"]


def test_an_empty_reference_is_not_a_pass_in_verify(tmp_path):
    from bench.harness import verify
    a = leg(tmp_path, "k__elf-rtl", "rtl", cycles=6, tfile=tensors({"x": [1, 2]}), group="k")
    write_group(tmp_path, "k", [("rtl", a["run_id"])], reference=tensors({}, dram=False))
    data = verify.verify_dir(tmp_path / "k")
    row = data["legs"][0]
    assert row["verdict"] == "not_checked" and row["recomputed"] is False and row["nodes_total"] == 0
    assert "the reference lists no tensor" in row["source"] and data["exit_code"] == 4
