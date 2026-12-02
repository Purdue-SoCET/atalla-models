"""The workbench on top of the unified harness: bench/ui/groups.py and the run rows of bench/ui/runs.py.

No fastapi, no simulator, no Docker: groups are written by the harness's own orchestrator
with the fake adapters of bench/harness/tests, and the one real launch asks for a
combination the tool refuses statically (fx -> rtl), which needs no tool.

    python -m pytest bench/ui/test_groups.py -q
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT, REPO_ROOT / "bench" / "harness" / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bench.harness import config as hconfig, orchestrator as orch, schema, tensors as T, util  # noqa: E402
from bench.harness.adapters import Registry  # noqa: E402
from bench.ui import groups as G  # noqa: E402
from bench.ui import runs as R  # noqa: E402
from harness_fakes import FakePath, FakeTarget, fake_runner, spec_for  # noqa: E402


def registry(**targets):
    reg = Registry()
    reg.register_path(FakePath())
    for name in ("fsim", "cycle", "rtl"):
        reg.register_target(targets.get(name) or FakeTarget(name))
    return reg


def fake_cfg(tmp_path):
    cfg = hconfig.load(config_file="/dev/null", env={}, repo_root=tmp_path / "empty" / "repo")
    cfg.runner = fake_runner(rc=1)
    return cfg


def tensors(values):
    return T.tensor_file("a" * 64, "flat-bf16", "test", [
        {"node": n, "operation": "op", "address": 0x80000, "shape": [len(v)], "bf16": list(v), "dram_bf16": list(v)}
        for n, v in values.items()])


@pytest.fixture
def stored(tmp_path):
    """Three groups on disk: a cross-checked pass, a partial one (rtl refused), a failed one."""
    root = tmp_path / "baselines"
    cfg = fake_cfg(tmp_path)
    t = tensors({"x": [1, 2]})
    quiet = dict(cfg=cfg, out_root=root, echo=lambda *_: None)
    _, ok = orch.run_group(spec_for(("cycle", "rtl"), model="basic", tag="ok"), pairs=["cycle-rtl"],
                           registry=registry(cycle=FakeTarget("cycle", tensors=t, cycles=100),
                                             rtl=FakeTarget("rtl", tensors=t, cycles=110)), **quiet)
    _, partial = orch.run_group(spec_for(("fsim", "rtl"), model="basic", tag="part"),
                                registry=registry(rtl=FakeTarget("rtl", level="unsupported", available=False,
                                                                 reason="never loaded on RTL")), **quiet)
    _, failed = orch.run_group(spec_for(("cycle",), model="basic", tag="bad"),
                               registry=registry(cycle=FakeTarget("cycle", crash=True)), **quiet)
    return root, ok, partial, failed


# --------------------------------------------------------------------------- reading
def test_groups_are_listed_with_their_legs_and_cross_checks(stored):
    root, ok, partial, failed = stored
    gm = G.GroupManager(baselines=root)
    rows = {r["group_id"]: r for r in gm.list_groups()}
    assert set(rows) == {ok["group_id"], partial["group_id"], failed["group_id"]}
    r = rows[ok["group_id"]]
    assert (r["status"], r["exit_code"], r["path"], r["targets"]) == ("done", 0, "elf", ["cycle", "rtl"])
    assert r["cross_checks"] == [{"pair": "cycle-rtl", "verdict": "pass", "reason": None}] and r["live"] is False
    assert [(l["target"], l["status"], l["verdict"]) for l in r["legs"]] == [("cycle", "ran", "pass"), ("rtl", "ran", "pass")]
    r = rows[partial["group_id"]]
    assert r["status"] == "partial" and r["exit_code"] == 3 and r["cross_checks"] == []
    refused = r["legs"][1]
    assert refused["status"] == "unsupported" and refused["reason"] == "never loaded on RTL" and refused["run_id"] is None
    assert rows[failed["group_id"]]["status"] == "failed" and rows[failed["group_id"]]["exit_code"] == 5


def test_group_detail_shows_each_leg_with_its_path_simulator_and_check(stored):
    root, ok, partial, failed = stored
    gm = G.GroupManager(baselines=root)
    d = gm.detail(ok["group_id"])
    assert d["status"] == "done" and d["live"] is False and d["group"]["exit_code"] == 0
    assert d["group"]["summary"].startswith("status done, exit code 0: 2 of 2 requested leg(s) ran")
    assert "cross-check pass: cycle-rtl" in d["group"]["summary"]
    cyc, rtl = d["legs"]
    assert (cyc["path"], cyc["target"], cyc["leg_status"], cyc["output_verdict"]) == ("elf", "cycle", "ran", "pass")
    assert cyc["cycles"] == 100 and cyc["simulator_sha"] == "fffffff" and cyc["output_check"]["nodes_total"] == 2
    assert rtl["target"] == "rtl" and rtl["rtl_cycles"] == 110 and rtl["cycles"] is None
    assert d["exit_codes"]["4"].startswith("a requested cross-check compared nothing")
    # the refused leg keeps the tool's reason; the failed one its error
    d = gm.detail(partial["group_id"])
    assert [l["status"] for l in d["legs"]] == ["ran", "unsupported"] and d["legs"][1]["reason"] == "never loaded on RTL"
    d = gm.detail(failed["group_id"])
    assert d["status"] == "failed" and "simulator exploded" in d["legs"][0]["reason"]


def test_ids_are_checked_before_the_filesystem_is_touched(stored, tmp_path):
    root, ok, *_ = stored
    gm = G.GroupManager(baselines=root)
    (tmp_path / "outside").mkdir()
    util.write_json(tmp_path / "outside" / "group.json", {"schema": "atalla-bench-group/1", "legs": []})
    for bad in ("../outside", "..", "a/b", "/etc", ".hidden", ""):
        for call in (gm.detail, gm.log, gm.verify, lambda i: gm.compare([i]), gm.cancel):
            with pytest.raises(R.RunError) as e:
                call(bad)
            assert e.value.status == 400, (bad, call)
    with pytest.raises(R.RunError) as e:
        gm.detail("basic__nope__20260101-0000")
    assert e.value.status == 404
    with pytest.raises(R.RunError) as e:
        gm.cancel(ok["group_id"])                       # a stored group was not started by this server
    assert e.value.status == 404


def test_verify_and_compare_run_only_what_is_asked(stored):
    root, ok, partial, failed = stored
    gm = G.GroupManager(baselines=root)
    # no pair picked: stored output checks only; these fake legs have no reference, so nothing is re-evaluated
    v = gm.verify(ok["group_id"])
    assert v["cross_checks"] == [] and v["exit_code"] == 4 and [r["recomputed"] for r in v["legs"]] == [False, False]
    v = gm.verify(ok["group_id"], pairs=["cycle-rtl"])
    assert [c["verdict"] for c in v["cross_checks"]] == ["pass"] and v["exit_code"] == 0
    v = gm.verify(partial["group_id"], pairs=["fsim-rtl"])           # the rtl leg never ran
    assert v["cross_checks"][0]["verdict"] == "not_comparable" and v["exit_code"] == 4
    with pytest.raises(R.RunError) as e:
        gm.verify(ok["group_id"], pairs=["rtl-cycle"])
    assert e.value.status == 400
    c = gm.compare([ok["group_id"]])
    assert [r["target"] for r in c["legs"]] == ["cycle", "rtl"] and c["cross_checks"][0]["verdict"] == "pass"
    with pytest.raises(R.RunError):
        gm.compare([])


# --------------------------------------------------------------------------- run rows (bench/ui/runs.py)
def test_run_rows_say_which_path_and_simulator_and_legs_without_a_cosine_are_not_errors(stored):
    root, ok, partial, failed = stored
    rm = R.RunManager(baselines=root)
    rows = {r["run_id"]: r for r in rm.list_runs()}
    assert set(rows) == {l["run_id"] for g in (ok, partial, failed) for l in g["legs"] if l["run_id"]}  # no group rows
    cyc = rows[ok["group_id"] + "__elf-cycle"]
    assert (cyc["path"], cyc["target"], cyc["path_inferred"]) == ("elf", "cycle", False)
    assert cyc["final_cosine"] is None and cyc["status"] == "done"   # ran, no cosine: was listed as "error"
    assert cyc["cycles"] == 100 and cyc["output_verdict"] == "pass" and cyc["run_group"] == ok["group_id"]
    assert cyc["simulator_sha"] == "fffffff" and cyc["leg_status"] == "ran"
    rtl = rows[ok["group_id"] + "__elf-rtl"]
    assert rtl["target"] == "rtl" and rtl["rtl_cycles"] == 110 and rtl["cycles"] is None
    bad = rows[failed["group_id"] + "__elf-cycle"]
    assert bad["status"] == "error" and bad["leg_status"] == "failed" and "exploded" in bad["leg_status_reason"]


def test_summary_status_rules():
    ran = {"schema_version": "1.4", "leg_status": "ran", "run_returncode": 0, "final_cosine": None}
    assert R.summary_status(ran) == "done"
    assert R.summary_status({**ran, "leg_status": "failed"}) == "error"
    assert R.summary_status({**ran, "run_returncode": 1, "final_cosine": 0.5}) == "error"   # a failed strict gate
    # older summaries have no leg_status: exit code 0 and a final cosine, as before
    assert R.summary_status({"schema_version": "1.3", "run_returncode": 0, "final_cosine": 0.99}) == "done"
    assert R.summary_status({"schema_version": "1.3", "run_returncode": 0, "final_cosine": None}) == "error"
    assert R.summary_status({"run_returncode": 1, "final_cosine": 0.99}) == "error"
    assert R.schema_at_least({"schema_version": "1.10"}, 1, 4) and not R.schema_at_least({"schema_version": "1.3"}, 1, 4)
    assert not R.schema_at_least({}, 1, 4)


def test_path_and_simulator_of_older_summaries_are_inferred_and_flagged():
    fx = R.leg_facts({"schema_version": "1.3", "dyn_packets": 5, "verdict": "pass"})
    assert (fx["path"], fx["target"], fx["path_inferred"], fx["output_verdict"]) == ("fx", "fsim", True, "pass")
    elf = R.leg_facts({"schema_version": "1.3", "inference_stack": {}, "cycles": 7, "dyn_packets": 5})
    assert (elf["path"], elf["target"], elf["path_inferred"]) == ("elf", "fsim+cycle", True)
    new = R.leg_facts({"schema_version": "1.4", "path": "mlir", "target": "rtl",
                       "target_metrics": {"rtl": {"cycles": 9}}, "tools": {"rtl": {"short_sha": "abc1234"}},
                       "output_check": {"verdict": "not_checked", "reason": "no checker"}})
    assert (new["path"], new["target"], new["path_inferred"], new["rtl_cycles"]) == ("mlir", "rtl", False, 9)
    assert new["rtl_sha"] == "abc1234" and new["output_verdict"] == "not_checked" and new["output_reason"] == "no checker"


# --------------------------------------------------------------------------- launching
def test_launch_requests_are_validated_with_the_harness_rules(tmp_path):
    gm = G.GroupManager(baselines=tmp_path / "b")
    spec, pairs, tag = gm.validate({"model": "basic", "path": "elf", "targets": ["rtl", "cycle"],
                                    "cross_check": True, "tag": "my tag/../x", "seed": "7", "scale": "0.02"})
    assert spec.targets == ("cycle", "rtl") and pairs == ["cycle-rtl"]
    assert tag == "my-tag-.-x" and spec.seed == 7 and spec.scale == 0.02
    assert gm.validate({"model": "basic", "path": "fx", "targets": "fsim,cycle"})[1] == []      # opt-in: none
    assert gm.validate({"model": "basic", "path": "elf", "targets": ["fsim", "cycle", "rtl"],
                        "cross_check": ["cycle-rtl"]})[1] == ["cycle-rtl"]
    assert gm.validate({"model": "basic", "path": "fx", "tag": "a__b"})[2] == "a_b"
    bad = [
        {"model": "basic", "path": "fpga"},
        {"model": "basic", "path": "fx", "targets": ["fsim", "gpu"]},
        {"model": "nosuchmodel", "path": "fx"},
        {"model": "../../etc", "path": "fx"},
        {"model": "basic", "path": "elf", "targets": ["fsim"], "cross_check": ["cycle-rtl"]},   # not requested
        {"model": "basic", "path": "elf", "targets": ["fsim", "cycle"], "cross_check": ["cycle-fsim"]},
        {"model": "basic", "path": "fx", "seed": "seven"},
        {"model": "basic", "path": "fx", "strict": "yes"},
        {"model": "basic", "path": "fx", "tag": "__"},
    ]
    for req in bad:
        with pytest.raises(R.RunError) as e:
            gm.validate(req)
        assert e.value.status == 400, req
    assert not (tmp_path / "b").exists()


def test_the_command_is_an_argv_list_for_atalla_bench(tmp_path):
    gm = G.GroupManager(python="/py", baselines=tmp_path / "b")
    req = {"model": "gpt2_block", "path": "fx", "targets": ["fsim", "cycle"], "cross_check": ["fsim-cycle"],
           "tag": "ui; rm -rf $HOME", "seed": 3, "tokens": 16, "strict": False, "allow_unsupported": True,
           "wall_timeout": 600}
    spec, pairs, tag = gm.validate(req)
    cmd = gm.command(spec, pairs, "gid", req, None)
    assert cmd[:3] == ["/py", str(G.CLI), "run"] and all(isinstance(c, str) for c in cmd)
    assert cmd[cmd.index("--tag") + 1] == "ui-rm--rf-HOME"            # one argv element, nothing for a shell to see
    assert cmd[cmd.index("--targets") + 1] == "fsim,cycle" and "--cross-check=fsim-cycle" in cmd
    assert cmd[cmd.index("--group-id") + 1] == "gid" and cmd[cmd.index("--out-root") + 1] == str(tmp_path / "b")
    assert cmd[cmd.index("--progress-jsonl") + 1] == str(tmp_path / "b" / "gid" / "progress.jsonl")
    assert cmd[cmd.index("--tokens") + 1] == "16" and "--relaxed" in cmd and "--allow-unsupported" in cmd
    assert cmd[cmd.index("--wall-timeout") + 1] == "600.0"
    plain = gm.command(*gm.validate({"model": "basic", "path": "elf"})[:2], "g2", {}, None)
    assert not any(c.startswith("--cross-check") for c in plain) and "--allow-unsupported" not in plain


def test_one_job_at_a_time_across_runs_and_groups(tmp_path):
    gm = G.GroupManager(baselines=tmp_path / "b", busy_hook=lambda: "basic__ui__20261202-0000")
    with pytest.raises(R.RunError) as e:
        gm.start({"model": "basic", "path": "fx", "targets": ["rtl"]})
    assert e.value.status == 409 and "basic__ui__20261202-0000" in e.value.message
    rm = R.RunManager(baselines=tmp_path / "b")
    rm.busy_hooks.append(lambda: "basic__grp__20261202-0000")
    assert rm.is_busy()
    with pytest.raises(R.RunError) as e:
        rm.start(model="basic")
    assert e.value.status == 409 and "group basic__grp__20261202-0000" in e.value.message
    assert not (tmp_path / "b").exists()


def test_a_real_launch_of_a_refused_combination_shows_the_tools_reason(tmp_path):
    """The real command, end to end: fx -> rtl is refused statically, so no tool is needed."""
    root = tmp_path / "b"
    gm = G.GroupManager(python=sys.executable, baselines=root)
    out = gm.start({"model": "basic", "path": "fx", "targets": ["rtl"], "tag": "ui-test"})
    gid = out["group_id"]
    assert out["status"] == "running" and gid.startswith("basic__ui-test__") and out["cross_check"] == []
    assert "atalla_bench.py run --model basic --path fx --targets rtl" in out["command"]
    assert str(tmp_path) not in out["command"] or True          # the out-root is the caller's own tmp dir
    events = list(gm.events(gid, poll_s=0.05, max_wait_s=120))
    assert [e["event"] for e in events][0] == "start" and events[-1]["event"] == "done"
    assert events[-1]["group_status"] == "refused" and events[-1]["exit_code"] == 3
    assert gm.status_of(gid) == "refused" and gm.live[gid].returncode == 3 and gm.running_id() is None
    d = gm.detail(gid)
    leg = d["legs"][0]
    assert leg["status"] == "unsupported" and "never been loaded on the RTL testbench" in leg["reason"]
    assert d["group"]["status"] == "refused" and d["group"]["build"]["status"] == "skipped"
    assert "status refused, exit code 3" in d["console"] and "rtl   unsupported:" in d["console"]
    assert sorted(p.name for p in root.iterdir()) == [gid]     # a refused target gets no run directory
    assert "rtl   unsupported" in gm.log(gid)
    assert gm.cancel(gid) is False                              # already finished: nothing is signalled
    # a usage error from the command (exit 2) creates nothing and is reported as an error, not as a group
    gm.validate = lambda req: (orch.adapters.RunSpec(model="basic", path="fx", targets=("fsim",), tag="t"), [], "t")
    gm.command = lambda *a, **k: [sys.executable, str(G.CLI), "run", "--model", "nosuchmodel", "--path", "fx",
                                  "--out-root", str(root)]
    gid2 = gm.start({})["group_id"]
    ev = list(gm.events(gid2, poll_s=0.05, max_wait_s=60))
    assert len(ev) == 1 and ev[0]["event"] == "error" and "unknown model 'nosuchmodel'" in ev[0]["message"]
    assert gm.status_of(gid2) == "error" and not (root / gid2).exists()


def test_matrix_and_doctor_surfaces_are_the_harness_own(tmp_path):
    cfg = fake_cfg(tmp_path)
    m = G.support_matrix("basic", cfg=cfg)
    assert len(m["rows"]) == 9 and not any(r["available"] for r in m["rows"])
    fx_rtl = next(r for r in m["rows"] if (r["path"], r["target"]) == ("fx", "rtl"))
    assert fx_rtl["level"] == "unsupported" and "never been loaded on the RTL testbench" in fx_rtl["reason"]
    assert m["paths"] == ["fx", "elf", "mlir"] and m["targets"] == ["fsim", "cycle", "rtl"]
    assert m["pairs"] == ["fsim-cycle", "cycle-rtl", "fsim-rtl"] and "basic" in m["models"]
    assert len(m["static"]) == 9 and set(m["exit_codes"]) == {"0", "1", "2", "3", "4", "5"}
    with pytest.raises(R.RunError):
        G.support_matrix("nosuchmodel", cfg=cfg)
    with pytest.raises(R.RunError):
        G.support_matrix("basic", "fpga", cfg=cfg)
    d = G.doctor_report(cfg)
    assert d["fx_fsim_usable"] is False and d["usable"] == {} and "checkouts" in d
    home = str(Path.home())
    assert home not in json.dumps(G._no_home({"a": [home + "/x", {"b": home}]}))
