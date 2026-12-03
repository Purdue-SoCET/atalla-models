"""Decision logic of the real path and target adapters, with the tools replaced by canned files.

``util.run_logged`` / ``subprocess.run`` are monkeypatched to drop the files the real
tool would write, so each test pins what the adapter concludes from them: ran, failed
(and why), or not checked. No compiler, simulator, Docker or torch is used.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from bench.harness import (config as hconfig, paths_elf, paths_fx, paths_mlir, schema, targets_cycle,
                           targets_rtl, tensors as T, util)
from bench.harness.adapters import BuildContext, BuildError, ProgramArtifact, RunSpec

from harness_fakes import fake_runner

SHA_A, SHA_B = "a" * 64, "b" * 64


def make_cfg(tmp_path, **checkouts):
    lines = "".join(f'{k} = "{v}"\n' for k, v in checkouts.items())
    f = tmp_path / "c.toml"
    f.write_text("[checkouts]\n" + lines)
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    cfg = hconfig.load(config_file=f, env={}, repo_root=repo)
    cfg.runner = fake_runner()
    return cfg


def make_ctx(cfg, tmp_path, wall=None, events=None):
    group = tmp_path / "runs" / "g"
    (group / "artifacts").mkdir(parents=True, exist_ok=True)
    said = []
    ctx = BuildContext(cfg=cfg, group_dir=group, artifacts_dir=group / "artifacts",
                       leg_dir=lambda t: tmp_path / "runs" / f"g__x-{t}", log=lambda m: None, env={},
                       group_id="g", progress=events.append if events is not None else None,
                       deadline=util.Deadline(wall), echo=said.append)
    ctx.said = said
    return ctx


def elf_artifact(tmp_path, sha=SHA_A, reference=None, path="elf"):
    elf = tmp_path / "output.elf"
    elf.write_bytes(b"\x7fELF")
    return ProgramArtifact(path=path, kind="elf", builder="test builder", root=tmp_path, files={"elf": elf},
                           programs=[{"name": "output.elf", "file": str(elf), "sha256": sha}], sha256=sha,
                           opt_level="O2", model_meta={"scale": 0.01, "seed": 42, "elf_bytes": 4},
                           reference=reference)


# --------------------------------------------------------------------------- ELF legs
def elf_summary(sha, notes=()):
    s = schema.blank_summary()
    s.update(model="basic", cycles=36940, notes=list(notes))
    schema.stamp(s, path="elf", target="cycle", leg_status="ran", opt_level="O2",
                 program=schema.program_block("elf", "atalla-inference build_model.py", linked=True, count=1, sha256=sha),
                 tools=schema.tools_block(), target_metrics=schema.target_metrics("cycle", cycles=36940),
                 output_check=schema.output_check("pass", source="t", nodes_total=9, nodes_passed=9))
    return s


def test_elf_leg_that_rebuilt_a_different_elf_is_failed(tmp_path, monkeypatch):
    inf = tmp_path / "atalla-inference"
    (inf / "atalla-sim").mkdir(parents=True)
    cfg = make_cfg(tmp_path, atalla_inference=inf)
    ctx = make_ctx(cfg, tmp_path)
    leg_dir = ctx.leg_dir("cycle")
    written = {"sha": SHA_B, "notes": [], "rc": 0}
    seen = {}

    def fake_run(cmd, log, **kw):
        seen["cmd"], seen["timeout"] = [str(c) for c in cmd], kw.get("timeout")
        leg_dir.mkdir(parents=True, exist_ok=True)
        util.write_json(leg_dir / "summary.json", elf_summary(written["sha"], written["notes"]))
        return written["rc"]

    monkeypatch.setattr(util, "run_logged", fake_run)
    spec = RunSpec(model="basic", path="elf", targets=("cycle",))
    res = paths_elf.run_leg(elf_artifact(tmp_path), spec, ctx, leg_dir, "cycle-accurate")
    assert res.status == "failed" and "rebuilt a different ELF" in res.reason
    assert SHA_B[:12] in res.reason and SHA_A[:12] in res.reason
    # the same program: the leg ran, and the driver's exit code travels to the orchestrator
    written.update(sha=SHA_A, rc=1)
    res = paths_elf.run_leg(elf_artifact(tmp_path), spec, ctx, leg_dir, "cycle-accurate")
    assert res.status == "ran" and res.reason is None and res.returncode == 1 and res.notes == []
    # the configured simulator is atalla-inference's own slot: no override flag is passed
    assert "--allow-sha-mismatch" not in seen["cmd"] and "--expect" in seen["cmd"]
    # no summary at all is an error, never an empty pass
    monkeypatch.setattr(util, "run_logged", lambda cmd, log, **kw: 3)
    (leg_dir / "summary.json").unlink()
    with pytest.raises(RuntimeError, match="wrote no summary.json"):
        paths_elf.run_leg(elf_artifact(tmp_path), spec, ctx, leg_dir, "cycle-accurate")


def test_a_simulator_that_is_not_the_pinned_one_is_named_on_the_leg(tmp_path, monkeypatch):
    inf, other = tmp_path / "atalla-inference", tmp_path / "other-sim"
    (inf / "atalla-sim").mkdir(parents=True)
    other.mkdir()
    cfg = make_cfg(tmp_path, atalla_inference=inf, atalla_sim=other)
    ctx = make_ctx(cfg, tmp_path, wall=600)
    leg_dir = ctx.leg_dir("cycle")
    pin = "atalla_sim at a7f2209c differs from atalla-inference's pin 42245aa1"
    seen = {}

    def fake_run(cmd, log, **kw):
        seen["cmd"], seen["timeout"] = [str(c) for c in cmd], kw.get("timeout")
        leg_dir.mkdir(parents=True, exist_ok=True)
        util.write_json(leg_dir / "summary.json", elf_summary(SHA_A, [pin, "unrelated note"]))
        return 0

    monkeypatch.setattr(util, "run_logged", fake_run)
    res = paths_elf.run_leg(elf_artifact(tmp_path), RunSpec(model="basic", path="elf", targets=("cycle",)),
                            ctx, leg_dir, "cycle-accurate")
    assert paths_elf.sim_is_not_the_slot(cfg) and "--allow-sha-mismatch" in seen["cmd"]
    assert res.status == "ran" and res.notes == [pin]          # shown under the leg's line, not buried
    assert 0 < seen["timeout"] <= 600                           # the group's wall-clock budget reaches the child


# --------------------------------------------------------------------------- RTL
HALT = "[system_tb] Halted and flushed after 40823 cycles\n- S i m u l a t i o n   R e p o r t: Verilator 5.028\n" \
       "- Verilator: $finish at 199us; walltime 17.888 s; speed 11 us/s\nAXI: 1 AR, 2 R beats\n"
ONE, TWO, THREE, FOUR = (T.float_to_bits(v) for v in (1.0, 2.0, 3.0, 4.0))


def reference_file(tmp_path, values=(ONE, TWO, THREE, FOUR)):
    ref = T.tensor_file(SHA_A, "flat-bf16", "test reference", [
        {"node": "out", "operation": "add", "address": 0x80000, "shape": [len(values)], "bf16": list(values)}]
        if values else [])
    p = tmp_path / "ref.json"
    p.write_text(json.dumps(ref))
    return p


def rtl_setup(tmp_path, monkeypatch, *, log=HALT, dump="@00080000\n80 3f 00 40 40 40 80 40\n",
              ranges="00000000 00001000\n00080000 00080008\n", docker_rc=0, elf2mem_rc=0, wall=None):
    rtl = tmp_path / "rtl"
    for rel in ("tb/elf/elf2mem.py", "obj_dir/system_vl/obj/Vsystem_tb"):
        (rtl / rel).parent.mkdir(parents=True, exist_ok=True)
        (rtl / rel).write_text("binary")
    cfg = make_cfg(tmp_path, rtl=rtl)
    calls = []
    cfg.runner = fake_runner(calls)
    events = []
    ctx = make_ctx(cfg, tmp_path, wall=wall, events=events)
    leg_dir = ctx.leg_dir("rtl")

    def fake_run(cmd, logfile, **kw):
        cmd = [str(c) for c in cmd]
        if cmd[0] != "docker":                              # elf2mem.py
            if elf2mem_rc == 0:
                (leg_dir / "prog.hex").write_text("00\n")
                (leg_dir / "prog.ranges").write_text(ranges)
            Path(logfile).write_text("elf2mem\n")
            return elf2mem_rc
        Path(logfile).write_text(log)
        if dump is not None:
            (leg_dir / "rtl.dump").write_text(dump)
        return docker_rc

    monkeypatch.setattr(util, "run_logged", fake_run)
    return cfg, ctx, leg_dir, calls, events


def run_rtl(tmp_path, monkeypatch, reference="default", **kw):
    cfg, ctx, leg_dir, calls, events = rtl_setup(tmp_path, monkeypatch, **kw)
    ref = reference_file(tmp_path) if reference == "default" else reference
    spec = RunSpec(model="basic", path="elf", targets=("rtl",), rtl_timeout_cycles=1000)
    res = targets_rtl.RtlTarget().run(elf_artifact(tmp_path, reference=ref), spec, ctx, leg_dir)
    return res, ctx, leg_dir, calls, events


def test_rtl_leg_that_halts_with_matching_values_ran_and_passes(tmp_path, monkeypatch):
    res, ctx, leg_dir, calls, events = run_rtl(tmp_path, monkeypatch)
    s = res.summary
    assert res.status == "ran" and res.returncode == 0 and schema.validate({**s, "run_group": "g", "cross_checks": []}) == []
    assert s["target_metrics"]["rtl"]["cycles"] == 40823 and s["cycles"] is None
    assert s["target_metrics"]["rtl"]["verilator_wall_s"] == 17.888
    assert s["target_metrics"]["rtl"]["docker_wall_s"] is not None        # the docker step is timed separately
    oc = s["output_check"]
    assert (oc["verdict"], oc["nodes_total"], oc["nodes_passed"]) == ("pass", 1, 1) and oc["final_cosine"] == pytest.approx(1.0)
    assert (leg_dir / "tensors.json").is_file() and res.tensors == leg_dir / "tensors.json"
    rtl = s["tools"]["rtl"]
    assert len(rtl["binary_sha256"]) == 64 and rtl["binary_mtime_utc"] and "not inspected" in rtl["memory_model"]
    assert any("identified by tools.rtl.binary_sha256" in n for n in s["notes"])
    # a line says the leg started and under which container name; the same goes to the progress stream
    assert any(l.startswith("rtl   started: docker container atalla-bench-rtl-") for l in ctx.said)
    assert [e["event"] for e in events] == ["rtl_container"]


def test_rtl_values_outside_tolerance_fail_the_check_but_the_leg_ran(tmp_path, monkeypatch):
    res, *_ = run_rtl(tmp_path, monkeypatch, dump="@00080000\n80 3f 00 40 40 40 00 41\n")     # last value 8.0, not 4.0
    oc = res.summary["output_check"]
    assert res.status == "ran" and oc["verdict"] == "fail" and oc["failing_nodes"] == ["out"]
    assert "outside tolerance: out" in oc["reason"]


def test_rtl_unknown_bytes_in_a_tensor_region_are_never_a_zero(tmp_path, monkeypatch):
    ref = reference_file(tmp_path, values=(ONE, 0, THREE, FOUR))                 # expects 0.0 where the dump has xx
    res, _, leg_dir, _, _ = run_rtl(tmp_path, monkeypatch, reference=ref,
                                    dump="@00080000\n80 3f xx xx 40 40 80 40\n")
    oc = res.summary["output_check"]
    assert res.status == "ran" and oc["verdict"] == "fail" and "unknown 'x' bytes" in oc["reason"]
    assert any("unknown ('x') bytes inside 1 tensor region(s) (2 bytes)" in n for n in res.summary["notes"])
    assert json.loads((leg_dir / "tensors.json").read_text())["tensors"][0]["unknown_bytes"] == 2


@pytest.mark.parametrize("log, expect", [
    ("[system_tb] TIMEOUT after 1000 cycles\n", "timed out after 1000 cycles"),
    (HALT + "AXI MODEL ERROR: address out of range\n", "memory model too small"),
    ("some output\nno halt here\n", "no 'Halted and flushed' line"),
])
def test_rtl_log_without_a_clean_halt_is_a_failed_leg(tmp_path, monkeypatch, log, expect):
    res, *_ = run_rtl(tmp_path, monkeypatch, log=log)
    s = res.summary
    assert res.status == "failed" and expect in res.reason and res.returncode != 0
    assert s["leg_status"] == "failed" and s["target_metrics"]["rtl"]["cycles"] is None
    assert s["output_check"]["verdict"] == "not_checked" and res.tensors is None


def test_rtl_refuses_an_image_that_does_not_fit_and_a_failed_conversion(tmp_path, monkeypatch):
    res, _, _, calls, _ = run_rtl(tmp_path, monkeypatch, ranges="00000000 00200000\n")
    assert res.status == "failed" and targets_rtl.NO_FIT in res.reason
    assert not any(c[:2] == ["docker", "kill"] for c in calls)
    res, *_ = run_rtl(tmp_path / "second", monkeypatch, elf2mem_rc=1)
    assert res.status == "failed" and "elf2mem.py failed (exit code 1)" in res.reason


def test_rtl_docker_step_killed_at_the_wall_clock_limit(tmp_path, monkeypatch):
    res, _, _, calls, _ = run_rtl(tmp_path, monkeypatch, docker_rc=util.RC_TIMEOUT, log="", dump=None, wall=5)
    assert res.status == "failed" and res.returncode == util.RC_TIMEOUT and "wall-clock limit" in res.reason
    kills = [c for c in calls if c[:2] == ["docker", "kill"]]
    assert len(kills) == 1 and kills[0][2].startswith("atalla-bench-rtl-")     # its own container, by name


def test_rtl_without_anything_to_compare_is_not_checked(tmp_path, monkeypatch):
    res, *_ = run_rtl(tmp_path, monkeypatch, reference=None)
    assert res.status == "ran" and res.summary["output_check"]["verdict"] == "not_checked"
    empty = reference_file(tmp_path / "e", values=()) if (tmp_path / "e").mkdir() is None else None
    res, *_ = run_rtl(tmp_path / "third", monkeypatch, reference=empty)
    oc = res.summary["output_check"]
    assert res.status == "ran" and oc["verdict"] == "not_checked" and oc["reason"] == "the reference lists no tensor"
    assert oc["nodes_total"] == 0
    res, *_ = run_rtl(tmp_path / "fourth", monkeypatch, dump=None)
    assert res.summary["output_check"]["reason"] == "the testbench wrote no memory dump"


# --------------------------------------------------------------------------- atalla-sim on FX programs
def fx_artifact(tmp_path, names=("matmul", "relu"), missing=()):
    progs = []
    for n in names:
        f = tmp_path / f"{n}.in"
        f.write_text("image")
        progs.append({"name": n, "file": str(f), "sha256": util.sha256_file(f), "op": n})
    return ProgramArtifact(path="fx", kind="fx-node-images", builder="run_graph", root=tmp_path, programs=progs,
                           sha256=util.images_sha256(progs), opt_level="O1",
                           model_meta={"missing_images": list(missing), "nodes_not_simulated": 1})


def run_fx_cycle(tmp_path, monkeypatch, outputs, wall=None, **art):
    sim = tmp_path / "atalla-sim"
    sim.mkdir(exist_ok=True)
    cfg = make_cfg(tmp_path, atalla_sim=sim)
    ctx = make_ctx(cfg, tmp_path, wall=wall)
    calls = []

    def fake_run(cmd, log, **kw):
        name = Path(cmd[2]).stem
        calls.append((name, kw.get("timeout")))
        seen.append({"shown": kw.get("shown"), "on_start": kw.get("on_start"), "log": Path(log)})
        out = outputs[name]
        if out == "timeout":
            return util.RC_TIMEOUT, ""
        return out

    seen = run_fx_cycle.seen = []
    monkeypatch.setattr(util, "run_captured", fake_run)
    spec = RunSpec(model="basic", path="fx", targets=("cycle",))
    res = targets_cycle.CycleTarget()._run_fx(fx_artifact(tmp_path, **art), spec, ctx, ctx.leg_dir("cycle"))
    return res, calls


def test_fx_cycle_sums_the_programs_and_never_checks_values(tmp_path, monkeypatch):
    res, _ = run_fx_cycle(tmp_path, monkeypatch, {"matmul": (0, "matmul.in: 4712 cycles (0.4 s)\n"),
                                                  "relu": (0, "relu.in: 288 cycles (0.0 s)\n")})
    s = res.summary
    assert res.status == "ran" and s["cycles"] == 5000 and res.returncode == 0
    assert s["target_metrics"]["cycle"]["programs_run"] == 2 and s["target_metrics"]["cycle"]["programs_failed"] == 0
    assert s["output_check"]["verdict"] == "not_checked" and "not read back from atalla-sim" in s["output_check"]["reason"]
    assert schema.validate({**s, "run_group": "g", "cross_checks": []}) == []
    # each per-node program is registered for cancellation and logged without a local path
    for call in run_fx_cycle.seen:
        assert callable(call["on_start"]) and call["log"].name == "run.log"
        assert str(tmp_path) not in call["shown"] and str(Path.home()) not in call["shown"]
        assert call["shown"].startswith("ATALLA_SIM_ROOT=<checkouts.atalla_sim> ") and "run_in_image.py" in call["shown"]


def test_fx_cycle_programs_really_run_in_their_own_session_and_are_registered(tmp_path):
    """No fake here: a tiny real program stands in for run_in_image.py."""
    import sys
    sim = tmp_path / "atalla-sim"
    sim.mkdir()
    cfg = make_cfg(tmp_path, atalla_sim=sim)
    (cfg.repo_root / "cycle_sim").mkdir()
    (cfg.repo_root / "cycle_sim" / "run_in_image.py").write_text(
        "import os, sys\nprint(f'{sys.argv[1]}: 42 cycles (0.0 s)')\nprint('sid', os.getsid(0) == os.getpid())\n")
    cfg.values["python.cycle"] = sys.executable
    ctx = make_ctx(cfg, tmp_path)
    ctx.env = dict(__import__("os").environ)
    res = targets_cycle.CycleTarget()._run_fx(fx_artifact(tmp_path), RunSpec(model="basic", path="fx", targets=("cycle",)),
                                              ctx, ctx.leg_dir("cycle"))
    assert res.status == "ran" and res.summary["cycles"] == 84
    assert ctx.active["proc"].poll() == 0                        # the child was registered, and has ended
    text = (ctx.leg_dir("cycle") / "run.log").read_text()
    assert text.count("sid True") == 2 and str(tmp_path) not in text.replace(str(tmp_path / "matmul.in"), "").replace(
        str(tmp_path / "relu.in"), "")                          # only the program's own output names a path


def test_fx_cycle_with_one_failing_node_is_failed_and_has_no_total(tmp_path, monkeypatch):
    res, calls = run_fx_cycle(tmp_path, monkeypatch, {
        "matmul": (1, "Traceback\nPacketContractError: two ALU ops in one packet\n"),
        "relu": (0, "relu.in: 288 cycles (0.0 s)\n")})
    s = res.summary
    assert res.status == "failed" and s["cycles"] is None and "node matmul: PacketContractError" in res.reason
    assert [c[0] for c in calls] == ["matmul", "relu"]              # every program is still listed
    per = {r["name"]: r for r in s["target_metrics"]["cycle"]["per_program"]}
    assert per["matmul"]["status"] == "failed" and per["relu"]["cycles"] == 288
    assert s["target_metrics"]["cycle"]["cycles"] is None           # a partial sum is not a model number


def test_fx_cycle_with_a_missing_image_or_a_timeout_is_failed(tmp_path, monkeypatch):
    ok = {"matmul": (0, "matmul.in: 10 cycles (0.0 s)\n"), "relu": (0, "relu.in: 5 cycles (0.0 s)\n")}
    res, _ = run_fx_cycle(tmp_path, monkeypatch, ok, missing=("add_3",))
    assert res.status == "failed" and "no .in image for emulated node(s): add_3" in res.reason and res.summary["cycles"] is None
    res, calls = run_fx_cycle(tmp_path / "t", monkeypatch, {"matmul": "timeout", "relu": ok["relu"]}, wall=7) \
        if (tmp_path / "t").mkdir() is None else (None, None)
    assert res.status == "failed" and res.returncode == util.RC_TIMEOUT and res.summary["cycles"] is None
    assert [c[0] for c in calls] == ["matmul"]                      # nothing is started after the budget is spent
    assert 0 < calls[0][1] <= 7


# --------------------------------------------------------------------------- MLIR legs
def mlir_artifact(tmp_path, report, unexplained=False, rc=0):
    out = tmp_path / "mlir"
    (out / "accel").mkdir(parents=True, exist_ok=True)
    native = out / "accel" / "run_cycle-accurate.json"
    native.write_text(json.dumps(report))
    art = elf_artifact(tmp_path, path="mlir")
    art.files["out"] = out
    art.native = {"cycle": native}
    art.model_meta.update(model_class="mlp.mlir", has_golden=True, runner_returncode=rc,
                          runner_rc_unexplained=unexplained)
    return art


def ingest(tmp_path, report, **kw):
    cfg = make_cfg(tmp_path)
    ctx = make_ctx(cfg, tmp_path)
    spec = RunSpec(model="mlp_pytorch_fixture", path="mlir", targets=("cycle",))
    return paths_mlir.ingest_leg(mlir_artifact(tmp_path, report, **kw), spec, ctx, ctx.leg_dir("cycle"), "cycle")


def test_mlir_report_for_another_elf_is_failed(tmp_path):
    good = {"status": 0, "cycles": 1234, "passed": True, "elf_sha256": SHA_A, "sim_revision": "4" * 40,
            "outputs": [{"index": 0, "elements": 6, "host_bit_mismatches": 0, "golden_bit_mismatches": 0},
                        {"index": 1, "elements": 4, "host_bit_mismatches": 0}]}
    res = ingest(tmp_path, good)
    oc = res.summary["output_check"]
    assert res.status == "ran" and res.summary["cycles"] == 1234 and oc["verdict"] == "pass"
    assert (oc["nodes_total"], oc["nodes_passed"]) == (2, 2)
    res = ingest(tmp_path, {**good, "elf_sha256": SHA_B})
    assert res.status == "failed" and res.reason == "the MLIR runner's report is for a different ELF"
    # the runner's verdict is passed through unchanged, FAIL included
    res = ingest(tmp_path, {**good, "passed": False, "outputs": [{"index": 0, "host_bit_mismatches": 2, "elements": 3}]})
    assert res.status == "ran" and res.summary["output_check"]["verdict"] == "fail"
    # no verdict from the runner is "not checked", not a pass
    res = ingest(tmp_path, {**good, "passed": None})
    assert res.summary["output_check"]["verdict"] == "not_checked"
    # a program that did not exit 0 has no count to report
    res = ingest(tmp_path, {**good, "status": 1})
    assert res.status == "failed" and "program status 1" in res.reason


def test_mlir_pass_that_compared_no_output_element_is_not_checked(tmp_path):
    """run_elf.py sets passed = (status == 0) and only narrows it per output: a plan without
    outputs reports PASS having compared nothing. That is not a pass here."""
    base = {"status": 0, "cycles": 1234, "passed": True, "elf_sha256": SHA_A, "sim_revision": "4" * 40}
    for outs in ([], None, [{"index": 0, "elements": 0, "host_bit_mismatches": 0}]):
        res = ingest(tmp_path, {**base, "outputs": outs})
        oc = res.summary["output_check"]
        assert res.status == "ran" and res.summary["cycles"] == 1234           # the leg ran: its cycles stand
        assert oc["verdict"] == "not_checked" and oc["nodes_passed"] == 0
        assert oc["reason"] == "the MLIR runner reported PASS but compared no output element"
        assert schema.validate({**res.summary, "run_group": "g", "cross_checks": []}) == []
    # one compared element is enough for the runner's verdict to stand, and a FAIL is never softened
    res = ingest(tmp_path, {**base, "outputs": [{"index": 0, "elements": 1, "host_bit_mismatches": 0}]})
    assert res.summary["output_check"]["verdict"] == "pass"
    res = ingest(tmp_path, {**base, "passed": False, "outputs": []})
    assert res.summary["output_check"]["verdict"] == "fail"


def test_mlir_runner_exit_code_that_no_report_explains_fails_the_leg(tmp_path):
    good = {"status": 0, "cycles": 1234, "passed": True, "elf_sha256": SHA_A}
    res = ingest(tmp_path, good, unexplained=True, rc=2)
    assert res.status == "failed" and "atalla-run.sh exited 2 although no simulator report shows" in res.reason


# --------------------------------------------------------------------------- FX build
def fx_build(tmp_path, monkeypatch, *, rc=0, verdict="pass", write=True, wall=None):
    cfg = make_cfg(tmp_path)
    ctx = make_ctx(cfg, tmp_path, wall=wall)
    run_dir = ctx.leg_dir("fsim")

    def fake_run(cmd, log, **kw):
        if write:
            (run_dir / "out").mkdir(parents=True, exist_ok=True)
            (run_dir / "out" / "matmul.in").write_text("image")
            util.write_json(run_dir / "metrics.json", {"kernel_metrics": [{"name": "matmul", "backend": "emulator"}]})
            util.write_json(run_dir / "summary.json", {
                "layers": [{"node": "matmul", "backend": "emulator", "op": "matmul"},
                           {"node": "softmax", "backend": "numpy", "op": "softmax"}],
                "opt_level": "O1", "output_check": {"verdict": verdict}, "tools": {}})
        Path(log).write_text("run_graph output\nlast line of the log\n")
        return rc

    monkeypatch.setattr(util, "run_logged", fake_run)
    return paths_fx.FxPath().build(RunSpec(model="basic", path="fx", targets=("fsim",)), ctx, ("fsim",))


def test_fx_build_takes_only_the_emulated_nodes(tmp_path, monkeypatch):
    art = fx_build(tmp_path, monkeypatch)
    assert [p["name"] for p in art.programs] == ["matmul"] and art.kind == "fx-node-images" and art.sha256
    assert art.model_meta["run_returncode"] == 0 and art.native["fsim"].name == "g__x-fsim"


def test_fx_build_errors(tmp_path, monkeypatch):
    with pytest.raises(BuildError, match="no usable metrics.json \\(exit code 1\\)"):
        fx_build(tmp_path / "a", monkeypatch, rc=1, write=False) if (tmp_path / "a").mkdir() is None else None
    # a strict miss exits 1 and says so in the verdict: that is a result, the programs are complete
    (tmp_path / "b").mkdir()
    art = fx_build(tmp_path / "b", monkeypatch, rc=1, verdict="fail")
    assert art.model_meta["run_returncode"] == 1 and len(art.programs) == 1
    # exit 1 with a pass (or no) verdict: run_graph stopped for another reason, nothing is trusted
    for i, verdict in enumerate(("pass", "not_checked", None)):
        (tmp_path / f"c{i}").mkdir()
        with pytest.raises(BuildError, match="exited 1 without a fail verdict"):
            fx_build(tmp_path / f"c{i}", monkeypatch, rc=1, verdict=verdict)
    (tmp_path / "d").mkdir()
    with pytest.raises(BuildError, match="9 s wall-clock limit"):
        fx_build(tmp_path / "d", monkeypatch, rc=util.RC_TIMEOUT, write=False, wall=9)
