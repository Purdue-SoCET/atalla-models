"""Group lifecycle: ids, directories, support decisions, build, legs, cross-checks.

Exit code of a run, first match wins: 2 usage error (nothing ran) > 5 a leg or
the build failed to execute > 1 an output check or a requested cross-check has
verdict fail > 3 a requested target was unsupported or unavailable (0 with
``allow_unsupported``) > 0.
"""
from __future__ import annotations

import json
import os
import signal
import time
import traceback
from pathlib import Path

from . import adapters, schema, util
from .adapters import BuildContext, BuildError, LegResult, RunSpec

GROUP_SCHEMA = "atalla-bench-group/1"
ORDER = ("fsim", "cycle", "rtl")
PAIRS = ("fsim-cycle", "cycle-rtl", "fsim-rtl")
EXIT_OK, EXIT_VERDICT, EXIT_USAGE, EXIT_UNSUPPORTED, EXIT_FAILED = 0, 1, 2, 3, 5


class UsageError(Exception):
    """Bad request; nothing was run (exit code 2)."""


def parse_targets(text: str | None) -> tuple[str, ...]:
    if not text:
        return ("fsim",)
    names = [t.strip() for t in text.split(",") if t.strip()]
    if names == ["all"]:
        return ORDER
    bad = [t for t in names if t not in ORDER]
    if bad:
        raise UsageError(f"unknown target(s) {', '.join(bad)}; choose from {', '.join(ORDER)} or all")
    return tuple(t for t in ORDER if t in names)


def parse_pairs(arg, targets: tuple[str, ...]) -> list[str]:
    """``--cross-check`` value -> pairs. None = not requested; True/"" = every pair
    among the requested targets; else a comma list, each naming two requested targets."""
    if arg is None or arg is False:
        return []
    if arg is True or arg == "":
        return [p for p in PAIRS if all(t in targets for t in p.split("-"))]
    out = []
    for p in [x.strip() for x in str(arg).split(",") if x.strip()]:
        if p not in PAIRS:
            raise UsageError(f"unknown cross-check pair {p!r}; choose from {', '.join(PAIRS)}")
        missing = [t for t in p.split("-") if t not in targets]
        if missing:
            raise UsageError(f"--cross-check {p} needs target(s) {', '.join(missing)} in --targets")
        if p not in out:
            out.append(p)
    return out


def leg_id(group_id: str, path: str, target: str) -> str:
    return f"{group_id}__{path}-{target}"


def _taken(out_root: Path, gid: str) -> bool:
    if (out_root / gid).exists():
        return True
    return out_root.is_dir() and any(out_root.glob(gid + "__*"))


def new_group_id(spec: RunSpec, out_root: Path, group_id: str | None = None, now=None) -> str:
    """``<model>__<tag>__<YYYYMMDD-HHMM>`` (UTC). A group never reuses an existing
    group or run directory: without an explicit id the tag gets ``-2``, ``-3`` ...
    (the workbench's rule); an explicit id that is taken is a usage error."""
    if group_id:
        if _taken(out_root, group_id):
            raise UsageError(f"--group-id {group_id} already exists under {out_root}")
        return group_id
    stamp = (now or util.now_utc()).strftime("%Y%m%d-%H%M")
    gid, n = f"{spec.model}__{spec.tag}__{stamp}", 2
    while _taken(out_root, gid):
        gid = f"{spec.model}__{spec.tag}-{n}__{stamp}"
        n += 1
    return gid


def stop_active(active: dict, runner) -> list[list[str]]:
    """Stop what this process started and nothing else: the docker container of an
    RTL leg, by its own unique name, with ``docker kill`` (``docker stop`` waits 10 s)."""
    cmds = []
    proc = active.get("proc")
    if proc is not None and proc.poll() is None:
        proc.terminate()                      # our own child (an engine script), never anything else
    name = active.get("container")
    if name:
        cmd = ["docker", "kill", name]
        cmds.append(cmd)
        runner(cmd, timeout=3.0)
    return cmds


def exit_code(group: dict, allow_unsupported: bool) -> int:
    legs = group["legs"]
    if group["build"]["status"] == "failed" or any(l["status"] == "failed" for l in legs):
        return EXIT_FAILED
    if any(l["verdict"] == "fail" for l in legs) or any(c["verdict"] == "fail" for c in group["cross_checks"]):
        return EXIT_VERDICT
    if any(l["status"] == "unsupported" for l in legs) and not allow_unsupported:
        return EXIT_UNSUPPORTED
    return EXIT_OK


def _n(v) -> str:
    return "-" if v is None else f"{v:,}" if isinstance(v, int) else str(v)


def leg_line(leg: dict, summary: dict | None) -> str:
    """One line per requested target: ran with headline numbers, failed, or unsupported."""
    t = leg["target"]
    if leg["status"] == "unsupported":
        return f"{t:<6}unsupported: {leg['reason']}"
    if leg["status"] == "failed":
        return f"{t:<6}failed: {leg['reason']}"
    s = summary or {}
    oc = s.get("output_check") or {}
    tools = s.get("tools") or {}
    sim = util.short(tools.get("rtl") if t == "rtl" else tools.get("simulator"))
    if t == "fsim":
        m = (s.get("target_metrics") or {}).get("fsim") or {}
        head = f"dyn packets {_n(m.get('dyn_packets'))}, retired instructions {_n(m.get('retired_instructions'))} " \
               f"(functional sim {sim})"
    elif t == "cycle":
        m = (s.get("target_metrics") or {}).get("cycle") or {}
        head = f"cycles {_n(m.get('cycles'))} (atalla-sim {sim})"
        if m.get("per_program"):
            head += f", sum over {m.get('programs_run')} per-node programs"
    else:
        m = (s.get("target_metrics") or {}).get("rtl") or {}
        head = f"RTL cycles {_n(m.get('cycles'))} (RTL {sim}, Verilator {(tools.get('rtl') or {}).get('verilator')})"
    check = f"output check {oc.get('verdict')}"
    if oc.get("nodes_total") is not None:
        check += f" {oc.get('nodes_passed')}/{oc.get('nodes_total')} nodes"
    if oc.get("final_cosine") is not None:
        check += f", final cosine {oc['final_cosine']:.6f}"
    if oc.get("verdict") != "pass" and oc.get("reason"):
        check += f" ({oc['reason']})"
    return f"{t:<6}ran: {head}; {check}  -> {leg['run_id']}"


def _failed_summary(spec: RunSpec, target: str, reason: str, artifact) -> dict:
    s = schema.blank_summary()
    s.update(model=spec.model, tag=spec.tag, scale=spec.scale, seed=spec.seed, seed_requested=spec.seed,
             timestamp_utc=util.now_utc().isoformat())
    kind = getattr(artifact, "kind", None) or "elf"
    schema.stamp(
        s, path=spec.path, target=target, leg_status="failed", leg_status_reason=reason,
        opt_level=getattr(artifact, "opt_level", None),
        program=schema.program_block(kind, getattr(artifact, "builder", "unknown"), linked=kind == "elf",
                                     count=len(getattr(artifact, "programs", []) or []),
                                     sha256=getattr(artifact, "sha256", None)),
        tools=schema.tools_block(),
        target_metrics=schema.target_metrics(target),
        output_check=schema.output_check("not_checked", source="bench/harness/orchestrator.py",
                                         reason="the leg did not finish"))
    return s


def run_group(spec: RunSpec, cfg, *, out_root, group_id: str | None = None, pairs=(),
              allow_unsupported: bool = False, progress_jsonl=None, dry_run: bool = False,
              registry=None, command: str | None = None, echo=print) -> tuple[int, dict]:
    """Run one group. Returns (exit code, group dict). Raises UsageError before anything runs."""
    reg = registry or adapters.REGISTRY
    out_root = Path(out_root)
    if spec.path not in reg.paths:
        raise UsageError(f"unknown path {spec.path!r}; choose from {', '.join(sorted(reg.paths))}")
    targets = tuple(t for t in ORDER if t in spec.targets)
    pairs = list(pairs)
    for p in pairs:
        if any(t not in targets for t in p.split("-")):
            raise UsageError(f"--cross-check {p} names a target that was not requested")
    gid = new_group_id(spec, out_root, group_id)
    path = reg.get_path(spec.path)

    support = {t: reg.combined_support(spec.path, t, spec, cfg) for t in targets}
    legs = []
    for t in targets:
        s = support[t]
        if s.usable:
            leg = {"target": t, "run_id": leg_id(gid, spec.path, t), "status": "pending", "reason": None}
        else:
            why = s.reason if s.level == "unsupported" else f"{s.level}, not available here: {s.reason}"
            leg = {"target": t, "run_id": None, "status": "unsupported", "reason": why}
        leg.update(support_level=s.level, verdict=None, cycles=None, rtl_cycles=None, dyn_packets=None,
                   simulator_sha=None, elapsed_s=None)
        legs.append(leg)
    runnable = tuple(l["target"] for l in legs if l["status"] == "pending")
    started = util.now_utc()
    group = {
        "schema": GROUP_SCHEMA, "group_id": gid, "model": spec.model, "path": spec.path, "tag": spec.tag,
        "spec": {k: (str(v) if isinstance(v, Path) else list(v) if isinstance(v, tuple) else dict(v)
                     if hasattr(v, "items") else v) for k, v in spec.__dict__.items()},
        "timestamp_utc": started.isoformat(), "status": "running", "exit_code": None,
        "command": command, "build": {"status": "pending", "reason": None, "elapsed_s": None},
        "artifact": None, "legs": legs, "cross_checks": [], "cross_checks_requested": pairs, "notes": [],
    }

    if dry_run:
        echo(f"group {gid} (dry run: nothing is created or run)")
        for l in legs:
            s = support[l["target"]]
            echo(f"  {l['target']:<6}{s.level}, " + ("would run" if s.usable else f"would not run: {l['reason']}"))
        if runnable:
            echo("commands:")
            for line in path.plan(spec, cfg, runnable):
                echo("  " + line)
            for t in runnable:
                for line in reg.get_target(t).plan(path, spec, cfg):
                    echo("  " + line)
        group["status"] = "dry-run"
        group["exit_code"] = EXIT_UNSUPPORTED if (len(runnable) < len(legs) and not allow_unsupported) else EXIT_OK
        return group["exit_code"], group

    group_dir = out_root / gid
    artifacts = group_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=False)
    log_path = group_dir / "group.log"

    def log(msg: str) -> None:
        with open(log_path, "a") as f:
            f.write(msg.rstrip("\n") + "\n")

    def save() -> None:
        util.write_json(group_dir / "group.json", group)

    progress_path = Path(progress_jsonl) if progress_jsonl else None

    def emit(ev: dict) -> None:
        if progress_path is None:
            return
        ev = {**ev}
        ev.setdefault("ts", time.time())
        with open(progress_path, "a") as f:
            f.write(json.dumps(ev) + "\n")
            f.flush()

    active: dict = {}
    ctx = BuildContext(cfg=cfg, group_dir=group_dir, artifacts_dir=artifacts,
                       leg_dir=lambda t: out_root / leg_id(gid, spec.path, t), log=log,
                       env=dict(os.environ), group_id=gid,
                       progress=emit if progress_path is not None else None, active=active)

    def on_term(signum, _frame):
        stop_active(active, cfg.runner)
        for l in legs:
            if l["status"] == "pending":
                l.update(status="failed", reason="cancelled")
        group.update(status="failed", exit_code=EXIT_FAILED)
        group["notes"].append(f"stopped by signal {signum}")
        try:
            save()
            emit({"event": "error", "message": "cancelled", "node": None})
        finally:
            os._exit(EXIT_FAILED)

    old_handlers = {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            old_handlers[sig] = signal.signal(sig, on_term)
        except ValueError:            # not the main thread (tests, embedded use)
            pass

    summaries: dict[str, dict] = {}
    try:
        save()
        emit({"event": "start", "model": spec.model, "mode": "group", "group_id": gid, "path": spec.path,
              "targets": list(targets), "total_nodes": None, "compute_nodes": None})
        echo(f"group {gid}: model {spec.model}, path {spec.path}, targets {', '.join(targets)}")
        for l in legs:
            if l["status"] == "unsupported":
                echo(leg_line(l, None))

        artifact = None
        if runnable:
            t0 = time.time()
            try:
                artifact = path.build(spec, ctx, runnable)
                group["build"].update(status="ok")
                group["artifact"] = {"kind": artifact.kind, "builder": artifact.builder,
                                     "sha256": artifact.sha256, "count": len(artifact.programs),
                                     "opt_level": artifact.opt_level}
                if artifact.reference is not None:       # relative to the group directory
                    group["artifact"]["reference"] = str(Path(artifact.reference).relative_to(group_dir))
                group["notes"] += [n for n in artifact.notes if n not in group["notes"]]
            except BuildError as e:
                group["build"].update(status="failed", reason=str(e))
            except Exception as e:  # noqa: BLE001  (an adapter bug must not lose the record)
                log(traceback.format_exc())
                group["build"].update(status="failed", reason=f"{type(e).__name__}: {e}")
            group["build"]["elapsed_s"] = round(time.time() - t0, 3)
            if artifact is None:
                echo(f"build failed: {group['build']['reason']}")
        else:
            group["build"].update(status="skipped", reason="no requested target can run")
        save()

        for l in legs:
            if l["status"] != "pending":
                continue
            t = l["target"]
            leg_dir = ctx.leg_dir(t)
            emit({"event": "leg_start", "target": t})
            t0 = time.time()
            if artifact is None:
                result = LegResult(t, "failed", "build failed: " + str(group["build"]["reason"]),
                                   util.read_json(leg_dir / "summary.json")
                                   or _failed_summary(spec, t, "build failed: " + str(group["build"]["reason"]), None))
                write_summary = leg_dir.is_dir()
            else:
                try:
                    result = reg.get_target(t).run(artifact, spec, ctx, leg_dir)
                except Exception as e:  # noqa: BLE001
                    log(traceback.format_exc())
                    why = f"{type(e).__name__}: {e}"
                    result = LegResult(t, "failed", why, _failed_summary(spec, t, why, artifact))
                write_summary = True
            s = result.summary
            if result.status == "failed":
                s["leg_status"], s["leg_status_reason"] = "failed", result.reason or s.get("leg_status_reason")
            s["run_id"] = l["run_id"]
            s.setdefault("notes", [])
            schema.stamp(s, run_group=gid, cross_checks=[])
            tools = s.get("tools") or schema.tools_block()
            tools["harness"] = util.tool(util.git_info(cfg.repo_root))
            s["tools"] = tools
            problems = schema.validate(s)
            if problems:
                s["notes"].append("schema 1.4 problems: " + "; ".join(problems))
                if result.status == "ran":
                    result.status, result.reason = "failed", "leg summary is not valid schema 1.4: " + problems[0]
                    s["leg_status"], s["leg_status_reason"] = "failed", result.reason
            if write_summary:
                leg_dir.mkdir(parents=True, exist_ok=True)
                util.write_json(leg_dir / "summary.json", s)
                summaries[t] = s
            else:
                l["run_id"] = None
            tm = (s.get("target_metrics") or {}).get(t) or {}
            sim = (s.get("tools") or {}).get("rtl" if t == "rtl" else "simulator") or {}
            l.update(status=result.status, reason=result.reason,
                     verdict=(s.get("output_check") or {}).get("verdict") if result.status == "ran" else None,
                     cycles=s.get("cycles"), rtl_cycles=tm.get("cycles") if t == "rtl" else None,
                     dyn_packets=s.get("dyn_packets"), simulator_sha=sim.get("short_sha"),
                     elapsed_s=round(time.time() - t0, 3) if result.elapsed_s is None else result.elapsed_s)
            echo(leg_line(l, s))
            emit({"event": "leg_done", "target": t, "status": l["status"], "verdict": l["verdict"],
                  "cycles": l["cycles"] if t != "rtl" else l["rtl_cycles"], "run_id": l["run_id"]})
            save()

        if pairs:
            from . import compare
            group["cross_checks"] = compare.cross_check_group(out_root, group, pairs)
            for t, s in summaries.items():
                rid = leg_id(gid, spec.path, t)
                s["cross_checks"] = [c for c in group["cross_checks"] if rid in c["legs"]]
                util.write_json(ctx.leg_dir(t) / "summary.json", s)
            echo(compare.render_cross_checks(group["cross_checks"]))

        code = exit_code(group, allow_unsupported)
        group.update(status="failed" if code == EXIT_FAILED else "done", exit_code=code)
        save()
        if code == EXIT_FAILED:
            why = group["build"]["reason"] if group["build"]["status"] == "failed" else \
                "; ".join(f"{l['target']}: {l['reason']}" for l in legs if l["status"] == "failed")
            emit({"event": "error", "message": str(why)[:500], "node": None, "group_id": gid})
        else:
            first = next(iter(summaries.values()), {})
            emit({"event": "done", "group_id": gid, "exit_code": code,
                  "final_cosine": first.get("final_cosine"), "rel_l2": first.get("rel_l2"),
                  "rel_max": first.get("rel_max"), "strict_pass": first.get("strict_pass"),
                  "elapsed_s": round(time.time() - started.timestamp(), 3),
                  "legs": [{k: l[k] for k in ("target", "status", "verdict", "cycles", "rtl_cycles")} for l in legs]})
        return code, group
    finally:
        for sig, h in old_handlers.items():
            signal.signal(sig, h)
