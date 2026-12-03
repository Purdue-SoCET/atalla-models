from __future__ import annotations

import json
import os

import pytest

from bench.harness import orchestrator as orch, schema, util
from bench.harness.adapters import RunSpec

from harness_fakes import FakePath, FakeTarget, fake_runner, spec_for


def run(cfg, reg, tmp_path, targets=("fsim",), **kw):
    lines = []
    code, group = orch.run_group(spec_for(targets, model=kw.pop("model", "m")), cfg, out_root=tmp_path / "runs",
                                 registry=reg, echo=lines.append, **kw)
    return code, group, lines


def test_layout_ids_and_group_json(cfg, make_registry, tmp_path):
    code, group, lines = run(cfg, make_registry(), tmp_path, ("fsim", "cycle"))
    assert code == 0
    gid = group["group_id"]
    assert gid.startswith("m__t__") and group["schema"] == "atalla-bench-group/1"
    root = tmp_path / "runs"
    assert sorted(p.name for p in root.iterdir()) == [gid, f"{gid}__elf-cycle", f"{gid}__elf-fsim"]
    assert (root / gid / "artifacts" / "prog.elf").is_file()
    on_disk = json.loads((root / gid / "group.json").read_text())
    assert on_disk == json.loads(json.dumps(group))
    assert on_disk["status"] == "done" and on_disk["exit_code"] == 0 and on_disk["cross_checks"] == []
    assert on_disk["artifact"] == {"kind": "elf", "builder": "fake builder", "sha256": "a" * 64, "count": 1,
                                   "opt_level": "O2"}
    assert [l["target"] for l in on_disk["legs"]] == ["fsim", "cycle"]
    for leg in on_disk["legs"]:
        s = json.loads((root / leg["run_id"] / "summary.json").read_text())
        assert schema.validate(s) == []
        assert s["run_id"] == leg["run_id"] and s["run_group"] == gid and s["cross_checks"] == []
        assert leg["status"] == "ran" and leg["verdict"] == "pass" and leg["support_level"] == "supported"
    assert on_disk["legs"][1]["cycles"] == 1000 and on_disk["legs"][0]["dyn_packets"] == 111
    assert any(l.startswith("fsim  ran:") for l in lines) and any(l.startswith("cycle ran:") for l in lines)
    assert "fffffff" in "".join(lines)             # every number is printed with the simulator short SHA


def test_unsupported_target_gets_no_directory_and_exit_3(cfg, make_registry, tmp_path):
    reg = make_registry(rtl=FakeTarget("rtl", level="unsupported", available=False, reason="never loaded on RTL"))
    code, group, lines = run(cfg, reg, tmp_path, ("fsim", "rtl"))
    assert code == 3
    rtl = group["legs"][1]
    assert rtl["status"] == "unsupported" and rtl["run_id"] is None and rtl["reason"] == "never loaded on RTL"
    names = [p.name for p in (tmp_path / "runs").iterdir()]
    assert not any(n.endswith("-rtl") for n in names)
    assert "rtl   unsupported: never loaded on RTL" in lines
    assert group["status"] == "partial"             # one leg ran, one was refused: not "done"
    assert lines[-1].startswith("status partial, exit code 3: 1 of 2 requested leg(s) ran; 1 refused as unsupported")
    code2, group2, _ = run(cfg, reg, tmp_path, ("fsim", "rtl"), allow_unsupported=True)
    assert code2 == 0 and group2["status"] == "partial"     # the exit code is waived, the record is not


def test_a_group_in_which_nothing_ran_is_refused_not_done(cfg, make_registry, tmp_path):
    reg = make_registry(rtl=FakeTarget("rtl", level="unsupported", available=False, reason="never loaded on RTL"))
    code, group, lines = run(cfg, reg, tmp_path, ("rtl",))
    assert code == 3 and group["status"] == "refused" and group["build"]["status"] == "skipped"
    assert "status refused, exit code 3: 0 of 1 requested leg(s) ran" in lines[-1]
    assert json.loads((tmp_path / "runs" / group["group_id"] / "group.json").read_text())["status"] == "refused"


def test_names_that_would_leave_the_out_root_are_usage_errors(cfg, make_registry, tmp_path):
    reg = make_registry()
    for kw in ({"model": "../x"}, {"model": "a/b"}, {"model": "a__b"}, {"model": ""}, {"model": ".hidden"}):
        with pytest.raises(orch.UsageError):
            run(cfg, reg, tmp_path, **kw)
    for tag in ("a/b", "..", "x__y", "-lead", "with space"):
        with pytest.raises(orch.UsageError):
            orch.run_group(spec_for(tag=tag), cfg, out_root=tmp_path / "runs", registry=reg, echo=lambda *_: None)
    for gid in ("../escape", "a/b", "/abs", ".."):
        with pytest.raises(orch.UsageError):
            run(cfg, reg, tmp_path, group_id=gid)
    assert not (tmp_path / "runs").exists() and not (tmp_path / "escape").exists()
    orch.check_names(spec_for(model="gpt2_block", tag="scale0.01-v2_b"), "gpt2_block__t__20261202-0000")


class RcTarget(FakeTarget):
    """A leg whose driver exits with ``rc`` while its summary says it ran."""

    def __init__(self, name, rc, **kw):
        super().__init__(name, **kw)
        self.rc = rc

    def run(self, artifact, spec, ctx, leg_dir):
        res = super().run(artifact, spec, ctx, leg_dir)
        res.returncode = self.rc
        return res


def test_a_driver_that_exits_nonzero_without_a_fail_verdict_fails_the_leg(cfg, make_registry, tmp_path):
    # exit 1 + verdict pass: nothing explains the exit code, so the numbers are not trusted
    code, group, lines = run(cfg, make_registry(cycle=RcTarget("cycle", 1)), tmp_path, ("cycle",))
    leg = group["legs"][0]
    assert code == 5 and leg["status"] == "failed" and leg["verdict"] is None and leg["cycles"] is None
    assert "exited 1 without a fail verdict" in leg["reason"]
    s = json.loads((tmp_path / "runs" / leg["run_id"] / "summary.json").read_text())
    assert s["leg_status"] == "failed" and schema.validate(s) == []
    # exit 1 + not_checked: same
    code, group, _ = run(cfg, make_registry(cycle=RcTarget("cycle", 3, verdict="not_checked")), tmp_path, ("cycle",))
    assert code == 5 and group["legs"][0]["status"] == "failed"
    # exit 1 + verdict fail: the strict gate explains it; the leg ran and the run exits 1
    code, group, _ = run(cfg, make_registry(cycle=RcTarget("cycle", 1, verdict="fail")), tmp_path, ("cycle",))
    assert code == 1 and group["legs"][0]["status"] == "ran" and group["legs"][0]["cycles"] == 1000


def test_a_leg_killed_at_the_wall_clock_limit_is_failed(cfg, make_registry, tmp_path):
    reg = make_registry(cycle=RcTarget("cycle", util.RC_TIMEOUT))
    code, group = orch.run_group(RunSpec(model="m", path="elf", targets=("cycle",), tag="t", wall_timeout_s=30),
                                 cfg, out_root=tmp_path / "runs", registry=reg, echo=lambda *_: None)
    assert code == 5 and group["legs"][0]["status"] == "failed"
    assert "30 s wall-clock limit" in group["legs"][0]["reason"]
    assert group["spec"]["wall_timeout_s"] == 30


def test_run_logged_kills_the_whole_process_group_at_the_limit(tmp_path):
    import sys
    import time
    marker = tmp_path / "grandchild-survived"
    grandchild = tmp_path / "grandchild.py"
    grandchild.write_text("import sys, time, pathlib\ntime.sleep(3)\npathlib.Path(sys.argv[1]).write_text('x')\n")
    child = tmp_path / "child.py"
    child.write_text("import subprocess, sys, time\n"
                     "subprocess.Popen([sys.executable, sys.argv[1], sys.argv[2]])\ntime.sleep(30)\n")
    t0 = time.monotonic()          # the clock the kill uses: wall time jumps when the machine suspends
    rc = util.run_logged([sys.executable, child, grandchild, marker], tmp_path / "log", timeout=1.0)
    assert rc == util.RC_TIMEOUT and time.monotonic() - t0 < 10
    assert "killed after 1 s" in (tmp_path / "log").read_text()
    time.sleep(3.5)
    assert not marker.exists()                      # the grandchild went with its parent
    d = util.Deadline(None)
    assert d.left() is None and util.Deadline(0).left() is None and 0 < util.Deadline(5).left() <= 5


def test_group_json_carries_no_absolute_path(cfg, make_registry, tmp_path):
    spec = RunSpec(model="m", path="elf", targets=("fsim",), tag="t", overrides=tmp_path / "ov" / "plan.json",
                   mlir_file=cfg.repo_root / "fixtures" / "x.mlir")
    _, group = orch.run_group(spec, cfg, out_root=tmp_path / "runs", registry=make_registry(), echo=lambda *_: None,
                              command=util.portable_command(["atalla_bench.py", "run", "--out-root", str(tmp_path / "runs"),
                                                             f"--overrides={tmp_path / 'ov' / 'plan.json'}"], (cfg.repo_root,)))
    assert group["spec"]["overrides"] == "plan.json" and group["spec"]["mlir_file"] == "fixtures/x.mlir"
    text = (tmp_path / "runs" / group["group_id"] / "group.json").read_text()
    assert str(tmp_path) not in text and '"/' not in text and "=/" not in text


def test_supported_but_unavailable_is_reported_as_such(cfg, make_registry, tmp_path):
    reg = make_registry(cycle=FakeTarget("cycle", available=False, reason="no atalla-sim checkout"))
    code, group, lines = run(cfg, reg, tmp_path, ("cycle",))
    assert code == 3 and group["legs"][0]["status"] == "unsupported"
    assert group["legs"][0]["reason"] == ("not available on this machine (the combination itself is "
                                          "supported): no atalla-sim checkout")
    assert reg.get_path("elf").builds == 0          # nothing can run, so nothing is built
    assert group["build"]["status"] == "skipped"


def test_failed_leg_exit_5_and_summary_records_it(cfg, make_registry, tmp_path):
    reg = make_registry(cycle=FakeTarget("cycle", crash=True))
    code, group, lines = run(cfg, reg, tmp_path, ("fsim", "cycle"))
    assert code == 5 and group["status"] == "failed"
    leg = group["legs"][1]
    assert leg["status"] == "failed" and "simulator exploded" in leg["reason"] and leg["verdict"] is None
    s = json.loads((tmp_path / "runs" / leg["run_id"] / "summary.json").read_text())
    assert s["leg_status"] == "failed" and "exploded" in s["leg_status_reason"] and s["cycles"] is None
    assert schema.validate(s) == []
    assert any(l.startswith("cycle failed:") for l in lines)


def test_verdict_fail_exit_1_but_the_leg_ran(cfg, make_registry, tmp_path):
    reg = make_registry(cycle=FakeTarget("cycle", verdict="fail"))
    code, group, _ = run(cfg, reg, tmp_path, ("cycle",))
    assert code == 1 and group["status"] == "done"
    assert group["legs"][0]["status"] == "ran" and group["legs"][0]["verdict"] == "fail"


def test_not_checked_does_not_fail_the_run(cfg, make_registry, tmp_path):
    reg = make_registry(cycle=FakeTarget("cycle", verdict="not_checked"))
    code, group, lines = run(cfg, reg, tmp_path, ("cycle",))
    assert code == 0 and group["legs"][0]["verdict"] == "not_checked"
    assert "not_checked" in "".join(lines)


def test_exit_code_precedence_5_over_1_over_3(cfg, make_registry, tmp_path):
    reg = make_registry(fsim=FakeTarget("fsim", verdict="fail"), cycle=FakeTarget("cycle", crash=True),
                        rtl=FakeTarget("rtl", level="unsupported", available=False, reason="x"))
    assert run(cfg, reg, tmp_path, ("fsim", "cycle", "rtl"))[0] == 5
    reg = make_registry(fsim=FakeTarget("fsim", verdict="fail"),
                        rtl=FakeTarget("rtl", level="unsupported", available=False, reason="x"))
    assert run(cfg, reg, tmp_path, ("fsim", "rtl"))[0] == 1
    assert run(cfg, reg, tmp_path, ("fsim", "rtl"), allow_unsupported=True)[0] == 1


def test_native_results_are_ingested_without_running_the_simulator(cfg, make_registry, tmp_path):
    fsim = FakeTarget("fsim")
    reg = make_registry(path=FakePath(native=("fsim",)), fsim=fsim)
    code, group, _ = run(cfg, reg, tmp_path, ("fsim", "cycle"))
    assert code == 0 and fsim.simulated == 0 and reg.get_target("cycle").simulated == 1
    assert group["legs"][0]["status"] == "ran"


def test_dry_run_creates_nothing(cfg, make_registry, tmp_path):
    reg = make_registry()
    code, group, lines = run(cfg, reg, tmp_path, ("fsim", "cycle"), dry_run=True)
    assert code == 0 and not (tmp_path / "runs").exists() and reg.get_path("elf").builds == 0
    assert any("fake-build m" in l for l in lines) and group["status"] == "dry-run"


def test_build_failure_marks_every_leg_failed(cfg, make_registry, tmp_path):
    reg = make_registry(path=FakePath(fail_build="compiler said no"))
    code, group, lines = run(cfg, reg, tmp_path, ("fsim", "cycle"))
    assert code == 5 and group["build"] == {**group["build"], "status": "failed", "reason": "compiler said no"}
    assert [l["status"] for l in group["legs"]] == ["failed", "failed"]
    assert all("compiler said no" in l["reason"] and l["run_id"] is None for l in group["legs"])
    assert reg.get_target("fsim").simulated == 0
    assert [p.name for p in (tmp_path / "runs").iterdir()] == [group["group_id"]]


def test_unknown_model_on_the_path_is_unsupported_with_the_reason(cfg, make_registry, tmp_path):
    code, group, lines = run(cfg, make_registry(), tmp_path, ("fsim",), model="nope")
    assert code == 3 and "no such model" in group["legs"][0]["reason"]


def test_usage_errors_run_nothing(cfg, make_registry, tmp_path):
    with pytest.raises(orch.UsageError):
        orch.parse_targets("fsim,fpga")
    with pytest.raises(orch.UsageError):
        orch.parse_pairs("cycle-rtl", ("fsim", "cycle"))          # rtl was not requested
    with pytest.raises(orch.UsageError):
        orch.parse_pairs("cycle-fsim", ("fsim", "cycle"))
    assert orch.parse_targets(None) == ("fsim",) and orch.parse_targets("all") == ("fsim", "cycle", "rtl")
    assert orch.parse_targets("rtl,fsim") == ("fsim", "rtl")
    assert orch.parse_pairs(None, ("fsim", "cycle")) == []
    assert orch.parse_pairs("", ("fsim", "cycle", "rtl")) == ["fsim-cycle", "cycle-rtl", "fsim-rtl"]
    # a requested cross-check that names no pair is refused, never dropped (it used to exit 0)
    for arg, targets in (("", ("fsim",)), (True, ("rtl",)), (",", ("fsim", "cycle"))):
        with pytest.raises(orch.UsageError, match="needs at least two of fsim,cycle,rtl"):
            orch.parse_pairs(arg, targets)
    with pytest.raises(orch.UsageError):
        run(cfg, make_registry(), tmp_path, ("fsim",), pairs=["cycle-rtl"])
    assert not (tmp_path / "runs").exists()


def test_group_ids_never_collide(cfg, make_registry, tmp_path):
    reg = make_registry()
    a = run(cfg, reg, tmp_path)[1]["group_id"]
    b = run(cfg, reg, tmp_path)[1]["group_id"]
    assert a != b and b.startswith("m__t-2__")
    # a plain run_benchmark.py directory of the same name blocks the id as well
    spec = spec_for()
    legacy = orch.new_group_id(spec, tmp_path / "other")
    (tmp_path / "other" / legacy).mkdir(parents=True)
    assert orch.new_group_id(spec, tmp_path / "other") != legacy
    with pytest.raises(orch.UsageError):
        run(cfg, reg, tmp_path, group_id=a)                      # explicit id that exists: usage error
    with pytest.raises(orch.UsageError):
        orch.new_group_id(spec, tmp_path / "runs", group_id=a)
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "g1__elf-fsim").mkdir()                   # a leg directory alone also blocks "g1"
    with pytest.raises(orch.UsageError):
        orch.new_group_id(spec, tmp_path / "x", group_id="g1")


def test_progress_events_have_one_start_and_one_terminal_event(cfg, make_registry, tmp_path):
    p = tmp_path / "progress.jsonl"
    code, group, _ = run(cfg, make_registry(), tmp_path, ("fsim", "cycle"), progress_jsonl=p)
    events = [json.loads(l) for l in p.read_text().splitlines()]
    names = [e["event"] for e in events]
    assert names == ["start", "leg_start", "leg_done", "leg_start", "leg_done", "done"]
    assert events[0]["mode"] == "group" and events[0]["group_id"] == group["group_id"]
    assert events[2] == {**events[2], "target": "fsim", "status": "ran", "verdict": "pass"}
    assert events[4]["cycles"] == 1000 and all("ts" in e for e in events)
    reg = make_registry(cycle=FakeTarget("cycle", crash=True))
    p2 = tmp_path / "p2.jsonl"
    run(cfg, reg, tmp_path, ("cycle",), progress_jsonl=p2)
    assert [json.loads(l)["event"] for l in p2.read_text().splitlines()][-1] == "error"


def test_cancel_kills_only_its_own_container():
    calls = []
    name = f"atalla-bench-rtl-{os.getpid()}"
    cmds = orch.stop_active({"container": name}, fake_runner(calls))
    assert calls == [["docker", "kill", name]] == cmds
    calls.clear()
    assert orch.stop_active({}, fake_runner(calls)) == [] and calls == []


def test_leg_line_wording():
    leg = {"target": "rtl", "status": "unsupported", "reason": "why", "run_id": None}
    assert orch.leg_line(leg, None) == "rtl   unsupported: why"
    leg = {"target": "cycle", "status": "failed", "reason": "boom", "run_id": "x"}
    assert orch.leg_line(leg, None) == "cycle failed: boom"


def test_the_group_budget_is_counted_on_the_monotonic_clock(monkeypatch):
    """Popen.wait(timeout) kills on the monotonic clock; a budget on time.time() would
    disagree with it across a suspend (wall time jumps, monotonic time does not)."""
    d = util.Deadline(100)
    real = util.time.time
    monkeypatch.setattr(util.time, "time", lambda: real() + 5000)      # the wall clock jumps ahead
    assert 99 < d.left() <= 100
    mono = util.time.monotonic
    monkeypatch.setattr(util.time, "monotonic", lambda: mono() + 60)
    assert 39 < d.left() <= 40


def test_run_captured_returns_the_output_and_logs_the_portable_command(tmp_path):
    import sys
    log = tmp_path / "log"
    log.write_text("earlier line\n")
    seen = []
    rc, out = util.run_captured([sys.executable, "-c", "import sys; print('to out'); print('to err', file=sys.stderr)"],
                                log, on_start=seen.append, shown="python -c <code>")
    assert rc == 0 and "to out" in out and "to err" in out and "earlier line" not in out and "$" not in out
    assert log.read_text().startswith("earlier line\n$ python -c <code>\n")
    assert len(seen) == 1 and os.getpgid(os.getpid()) != seen[0].pid       # its own session, and registered
    # a tool that prints its argument: the labels are applied to its output too, in the log and in the text
    rc, out = util.run_captured([sys.executable, "-c", "import sys; print(sys.argv[1] + ': 42 cycles')",
                                 str(tmp_path / "runs" / "leg" / "a.in")], log, shown="tool a.in",
                                labels={tmp_path / "runs": "<out-root>"})
    assert rc == 0 and out == "<out-root>/leg/a.in: 42 cycles\n"
    assert log.read_text().endswith("$ tool a.in\n<out-root>/leg/a.in: 42 cycles\n") and str(tmp_path) not in log.read_text()
    cmd = util.portable_command(["/opt/py/bin/python", "/srv/u/rtl/tb/elf2mem.py", "/srv/u/runs/g__elf-rtl/prog",
                                 "--out=/srv/u/runs/g/x"],
                                (), {"/srv/u/rtl": "<checkouts.rtl>", "/srv/u/runs/g__elf-rtl": "<leg dir>",
                                     "/srv/u/runs/g": "<group>"})
    assert "/srv/u" not in cmd and "<checkouts.rtl>/tb/elf2mem.py" in cmd and "<leg dir>/prog" in cmd
    assert "--out=<group>/x" in cmd and cmd.startswith("python ")
    assert util.relabel(["-v", "/srv/u/rtl:/rtl:ro", "/rtl/bin +memfile=/out/p"], {"/srv/u/rtl": "<checkouts.rtl>"}) \
        == ["-v", "<checkouts.rtl>:/rtl:ro", "/rtl/bin +memfile=/out/p"]
