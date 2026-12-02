"""Fake adapters so the orchestrator is tested without any tool."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.harness import adapters, config as hconfig, schema, util  # noqa: E402
from bench.harness.adapters import (BuildError, LegResult, PathAdapter, ProgramArtifact, Registry,  # noqa: E402
                                    RunSpec, Support, TargetAdapter)


def fake_runner(calls=None, rc=0):
    def run(cmd, timeout=30.0, env=None, cwd=None):
        if calls is not None:
            calls.append([str(c) for c in cmd])
        return rc, ""
    return run


def leg_summary(spec, target, artifact, *, verdict="pass", cycles=None, status="ran", reason=None):
    s = schema.blank_summary()
    s.update(model=spec.model, tag=spec.tag, cycles=cycles if target == "cycle" else None,
             dyn_packets=111 if target == "fsim" else None, timestamp_utc="2026-12-02T00:00:00+00:00")
    metrics = {"fsim": dict(dyn_packets=111, scope=schema.SCOPE_ELF),
               "cycle": dict(cycles=cycles, scope=schema.SCOPE_ELF),
               "rtl": dict(cycles=cycles, scope=schema.SCOPE_ELF)}[target]
    check = schema.output_check(verdict, source="fake", reason="fake: nothing to check"
                                if verdict == "not_checked" else None, nodes_total=2,
                                nodes_passed=2 if verdict == "pass" else 1)
    schema.stamp(s, path=spec.path, target=target, leg_status=status, leg_status_reason=reason,
                 opt_level="O2", program=schema.program_block(artifact.kind, artifact.builder, linked=True,
                                                              count=1, sha256=artifact.sha256),
                 tools=schema.tools_block(simulator=util.tool({"sha": "f" * 40, "short_sha": "fffffff"},
                                                              name="fake-sim")),
                 target_metrics=schema.target_metrics(target, **metrics), output_check=check)
    return s


class FakePath(PathAdapter):
    name = "elf"              # a real path name, so leg summaries validate
    artifact_kind = "elf"

    def __init__(self, fail_build=None, native=()):
        self.fail_build, self.native, self.builds = fail_build, tuple(native), 0

    def supports(self, spec, cfg):
        if spec.model == "nope":
            return Support("unsupported", False, "no such model on the fake path")
        return Support("supported", True, None)

    def build(self, spec, ctx, targets):
        self.builds += 1
        if self.fail_build:
            raise BuildError(self.fail_build)
        (ctx.artifacts_dir / "prog.elf").write_bytes(b"\x7fELF fake")
        art = ProgramArtifact(path=self.name, kind="elf", builder="fake builder", root=ctx.artifacts_dir,
                              files={"elf": ctx.artifacts_dir / "prog.elf"},
                              programs=[{"name": "prog", "file": "prog.elf", "sha256": "a" * 64}],
                              sha256="a" * 64, opt_level="O2")
        for t in self.native:
            d = ctx.artifacts_dir / f"native-{t}"
            d.mkdir()
            util.write_json(d / "summary.json", leg_summary(spec, t, art, cycles=1234))
            art.native[t] = d
        return art

    def plan(self, spec, cfg, targets):
        return ["fake-build " + spec.model]


class FakeTarget(TargetAdapter):
    def __init__(self, name, *, level="supported", available=True, reason=None, verdict="pass",
                 status="ran", cycles=1000, crash=False, tensors=None):
        self.name = name
        self.level, self.available, self.reason = level, available, reason
        self.verdict, self.status, self.cycles, self.crash, self.tensors = verdict, status, cycles, crash, tensors
        self.simulated = 0

    def supports(self, path, spec, cfg):
        return Support(self.level, self.available, self.reason)

    def run(self, artifact, spec, ctx, leg_dir):
        if self.name in artifact.native:           # the path's own driver already ran this target
            s = util.read_json(artifact.native[self.name] / "summary.json")
            return LegResult(self.name, "ran", None, s)
        self.simulated += 1
        if self.crash:
            raise RuntimeError("simulator exploded")
        leg_dir.mkdir(parents=True, exist_ok=True)
        s = leg_summary(spec, self.name, artifact, verdict=self.verdict, cycles=self.cycles,
                        status=self.status, reason="it stopped" if self.status == "failed" else None)
        t = None
        if self.tensors is not None:
            t = leg_dir / "tensors.json"
            util.write_json(t, self.tensors)
        return LegResult(self.name, self.status, "it stopped" if self.status == "failed" else None, s, t)


def spec_for(targets=("fsim",), model="m", tag="t"):
    return RunSpec(model=model, path="elf", targets=tuple(targets), tag=tag)
