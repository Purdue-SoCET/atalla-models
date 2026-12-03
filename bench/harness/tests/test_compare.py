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


def test_a_cross_check_pass_never_rests_on_zero_compared_elements(tmp_path):
    """Tensors are not the unit: a file whose value lists are empty compares nothing."""
    full = tensors({"x": [1, 2], "y": [3]})
    v = compare.compare_tensors(full, full)
    assert v["equal"] is True and v["elements_compared"] == 7 and v["not_compared"] == []   # raw regions: 4 + 3
    assert (v["tensors_common"], v["tensors_compared"], v["tensors_equal"]) == (2, 2, 2)
    # every list emptied on both sides, raw regions removed: 2 tensors "in common", no element
    empty = tensors({"x": [], "y": []}, dram=False)
    v = compare.compare_tensors(empty, empty)
    assert v["equal"] is False and v["elements_compared"] == 0
    assert (v["tensors_common"], v["tensors_compared"], v["tensors_equal"]) == (2, 0, 0)
    assert [n["node"] for n in v["not_compared"]] == ["x", "y"] and "no element" in v["not_compared"][0]["reason"]
    a = leg(tmp_path, "c", "cycle", cycles=1, tfile=empty)
    b = leg(tmp_path, "r", "rtl", cycles=2, tfile=empty)
    rec = compare.cross_check(a, b, "cycle-rtl")
    assert rec["verdict"] == "fail" and "no element was compared" in rec["reason"] and "not compared: x" in rec["reason"]
    assert "0/2" in compare.render_cross_checks([rec])
    # one empty tensor among good ones is enough to deny the pass, and so is a length difference
    part = tensors({"x": [1, 2], "y": []}, dram=False)
    v = compare.compare_tensors(part, part)
    assert v["equal"] is False and v["elements_compared"] == 2 and [n["node"] for n in v["not_compared"]] == ["y"]
    v = compare.compare_tensors(tensors({"x": [1, 2]}, dram=False), tensors({"x": [1, 2, 3]}, dram=False))
    assert v["equal"] is False and "lengths differ (2 vs 3" in v["not_compared"][0]["reason"]
    assert v["first_mismatch"] is None


def test_a_tensor_file_of_another_program_fails_the_cross_check(tmp_path):
    good = tensors({"x": [1, 2]})
    other = tensors({"x": [1, 2]}, sha="0" * 64)               # equal values, read from another program
    a = leg(tmp_path, "f", "fsim", tfile=good)
    b = leg(tmp_path, "c", "cycle", cycles=5, tfile=other)
    rec = compare.cross_check(a, b, "fsim-cycle")
    assert rec["verdict"] == "fail" and rec["values"] is None and rec["program_equal"] is True
    assert rec["reason"] == "tensors.json of c is of another program"
    # a file that names no program is compared as before
    unnamed = tensors({"x": [1, 2]}, sha=None)
    c = leg(tmp_path, "c2", "cycle", cycles=5, tfile=unnamed)
    assert compare.cross_check(a, c, "fsim-cycle")["verdict"] == "pass"


def test_verify_never_drops_a_requested_cross_check(tmp_path, capsys):
    import pytest
    from bench import atalla_bench
    from bench.harness import verify
    one = T.float_to_bits(1.0)
    ref = tensors({"x": [one]}, dram=False)
    a = leg(tmp_path, "s__elf-fsim", "fsim", tfile=tensors({"x": [one]}), group="s")
    write_group(tmp_path, "s", [("fsim", a["run_id"])], reference=ref)
    # pairs asked of a single leg: a usage error, not an output check that exits 0
    for kw in ({"pairs": ["fsim-cycle"]}, {"all_pairs": True}):
        with pytest.raises(orch.UsageError, match="pairs name the legs of a group"):
            verify.verify_dir(tmp_path / "s__elf-fsim", **kw)
    assert verify.verify_dir(tmp_path / "s__elf-fsim")["exit_code"] == 0       # without pairs a leg is fine
    # a malformed pair is a usage error wherever it enters, never a ValueError
    for bad in ("bogus", "fsim-cycle-rtl", "cycle-fsim", ""):
        with pytest.raises(orch.UsageError, match="unknown cross-check pair"):
            verify.verify_dir(tmp_path / "s", pairs=[bad])
    # every pair of a group with one leg: nothing can be formed -> exit 4 with the note
    data = verify.verify_dir(tmp_path / "s", all_pairs=True)
    assert data["exit_code"] == 4 and data["cross_checks"] == [] and data["note"] == verify.NO_PAIR
    assert data["legs"][0]["verdict"] == "pass" and data["legs"][0]["recomputed"] is True
    # a named pair whose other leg is not in the group: not_comparable, exit 4
    data = verify.verify_dir(tmp_path / "s", pairs=["fsim-cycle"])
    assert data["exit_code"] == 4 and data["cross_checks"][0]["verdict"] == "not_comparable"
    # the command line: exit 2 and one "error:" line, no traceback
    capsys.readouterr()
    base = ["--config", "/dev/null", "verify", "--out-root", str(tmp_path)]
    for argv in (["s", "--pair", "bogus"], ["s", "--pair", "fsim-cycle-rtl"], ["s__elf-fsim", "--pair", "fsim-cycle"],
                 ["s__elf-fsim", "--targets"]):
        assert atalla_bench.main(base + argv) == 2
        io = capsys.readouterr()
        assert io.err.startswith("error: ") and "Traceback" not in io.err and io.out == ""
    assert atalla_bench.main(base + ["s", "--targets"]) == 4
    assert "exit code 4: " + verify.NO_PAIR in capsys.readouterr().out


def test_run_with_a_cross_check_and_one_target_is_a_usage_error(tmp_path, capsys):
    from bench import atalla_bench
    root = tmp_path / "runs"
    for extra in (["--cross-check"], ["--cross-check", ","]):
        code = atalla_bench.main(["--config", "/dev/null", "run", "--model", "basic", "--path", "fx", "--targets", "fsim",
                                  "--out-root", str(root), *extra])
        assert code == 2 and "--cross-check needs at least two of fsim,cycle,rtl" in capsys.readouterr().err
    assert not root.exists()                                    # nothing ran, nothing was created


def test_verify_lists_the_legs_that_did_not_run_and_exits_4_on_a_failed_one(tmp_path, capsys):
    from bench.harness import verify
    one = T.float_to_bits(1.0)
    ref = tensors({"x": [one]}, dram=False)
    a = leg(tmp_path, "p__elf-fsim", "fsim", tfile=tensors({"x": [one]}), group="p")
    write_group(tmp_path, "p", [("fsim", a["run_id"])], reference=ref)
    g = json.loads((tmp_path / "p" / "group.json").read_text())
    refused = {"target": "rtl", "run_id": None, "status": "unsupported", "reason": "no RTL for this path"}
    g["legs"].append(refused)
    util.write_json(tmp_path / "p" / "group.json", g)
    data = verify.verify_dir(tmp_path / "p")
    assert data["exit_code"] == 0 and [l["target"] for l in data["not_ran"]] == ["rtl"]    # a refusal is not a failure
    assert verify.main_verify("p", tmp_path) == 0
    assert "  rtl: refused as unsupported: no RTL for this path" in capsys.readouterr().out
    # a leg that failed has a summary.json too; it is listed, not re-evaluated, and the exit code is 4
    c = leg(tmp_path, "p__elf-cycle", "cycle", cycles=3, status="failed", tfile=tensors({"x": [one]}), group="p")
    g["legs"].append({"target": "cycle", "run_id": c["run_id"], "status": "failed", "reason": "boom"})
    util.write_json(tmp_path / "p" / "group.json", g)
    data = verify.verify_dir(tmp_path / "p")
    assert [r["run_id"] for r in data["legs"]] == ["p__elf-fsim"] and data["legs"][0]["verdict"] == "pass"
    assert data["exit_code"] == 4 and data["note"] == "a leg of the group failed: cycle"
    assert verify.main_verify("p", tmp_path) == 4
    out = capsys.readouterr().out
    assert "  cycle: failed: boom" in out and "  rtl: refused as unsupported" in out and "exit code 4" in out
    # a failing verdict still outranks it
    util.write_json(tmp_path / "p__elf-fsim" / "tensors.json", tensors({"x": [T.float_to_bits(5.0)]}))
    assert verify.verify_dir(tmp_path / "p")["exit_code"] == 1


def test_verify_of_a_group_with_emptied_value_lists_is_not_a_pass(tmp_path):
    """The reviewer's case: every bf16 list emptied and the raw regions removed, in the
    reference and in two legs. It used to print pass 2/2 everywhere and exit 0."""
    from bench.harness import verify
    empty = tensors({"x": [], "y": []}, dram=False)
    a = leg(tmp_path, "e__elf-fsim", "fsim", tfile=empty, group="e")
    b = leg(tmp_path, "e__elf-cycle", "cycle", cycles=4, tfile=empty, group="e")
    write_group(tmp_path, "e", [("fsim", a["run_id"]), ("cycle", b["run_id"])], reference=empty)
    data = verify.verify_dir(tmp_path / "e", pairs=["fsim-cycle"])
    assert [r["verdict"] for r in data["legs"]] == ["not_checked", "not_checked"]
    assert all(r["recomputed"] is False and r["elements_compared"] == 0 for r in data["legs"])
    assert [(r["nodes_passed"], r["nodes_total"]) for r in data["legs"]] == [(0, 2), (0, 2)]     # never "2/2"
    assert data["cross_checks"][0]["verdict"] == "fail" and data["exit_code"] == 1
    assert verify.verify_dir(tmp_path / "e")["exit_code"] == 4          # output checks alone: nothing was checked
