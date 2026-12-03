"""Cycle-simulator target (atalla-sim)."""
from __future__ import annotations

import re
import time
from pathlib import Path

from . import doctor, matrix, schema, util
from .adapters import BuildContext, LegResult, PathAdapter, ProgramArtifact, RunSpec, Support, TargetAdapter, \
    register_target

CYCLES_RE = re.compile(r"(\d+) cycles")
FX_NOT_CHECKED = ("values are not read back from atalla-sim for FX per-node programs; the "
                  "functional-sim leg carries the numerical check")


def parse_cycles(text: str) -> int | None:
    """``<image>: N cycles (T s)`` as printed by atalla-sim tools/run_kernel.py."""
    m = None
    for m in CYCLES_RE.finditer(text):
        pass
    return int(m.group(1)) if m else None


def failure_message(text: str) -> str:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    for l in reversed(lines):
        if "Error" in l or "error" in l or "limit" in l:
            return l[:300]
    return (lines[-1][:300] if lines else "no output")


class CycleTarget(TargetAdapter):
    name = "cycle"

    def supports(self, path: PathAdapter, spec: RunSpec, cfg) -> Support:
        row = matrix.STATIC[(path.name, self.name)]
        why = None
        if path.name == "fx":
            why = doctor.missing_reason(doctor.probe_cycle(cfg) + doctor.probe_cycle_fx(cfg))
        elif path.name == "elf":
            why = doctor.missing_reason(doctor.probe_cycle(cfg)[:2])     # runs in python.elf
        return Support(row["level"], why is None, why, tuple(row["limits"]))

    def _fx_command(self, cfg, image, limit: int) -> list[str]:
        return [cfg.get("python.cycle"), str(cfg.repo_root / "cycle_sim" / "run_in_image.py"), str(image),
                "--limit", str(limit)]

    def plan(self, path, spec, cfg):
        if path.name == "fx":
            return ["ATALLA_SIM_ROOT=<checkouts.atalla_sim> "
                    + util.quote(self._fx_command(cfg, "<leg dir fx-fsim>/out/<node>.in", spec.limit))
                    + "    # once per emulated node"]
        if path.name == "elf":
            from . import paths_elf
            return [util.quote(paths_elf.leg_command(spec, cfg, "cycle-accurate", Path("<leg dir elf-cycle>"),
                                                     Path("<group>/artifacts/work")))]
        return ["# cycle leg: ingest run_cycle-accurate.json written by the MLIR runner"]

    def run(self, artifact: ProgramArtifact, spec: RunSpec, ctx: BuildContext, leg_dir: Path) -> LegResult:
        if artifact.path == "elf":
            from . import paths_elf
            return paths_elf.run_leg(artifact, spec, ctx, leg_dir, "cycle-accurate")
        if artifact.path == "mlir":
            from . import paths_mlir
            return paths_mlir.ingest_leg(artifact, spec, ctx, leg_dir, "cycle")
        return self._run_fx(artifact, spec, ctx, leg_dir)

    def _run_fx(self, artifact, spec, ctx, leg_dir: Path) -> LegResult:
        """Each emulated node's ``.in`` image on atalla-sim, one cold start per program."""
        cfg = ctx.cfg
        sim = cfg.path("checkouts.atalla_sim")
        leg_dir.mkdir(parents=True, exist_ok=True)
        env = {**ctx.env, "ATALLA_SIM_ROOT": str(sim), "PYTHONDONTWRITEBYTECODE": "1"}
        started = util.now_utc()
        t0 = time.time()
        per_program, failed = [], []
        timed_out = False
        log = leg_dir / "run.log"
        log.write_text("")
        # run.log is not git-ignored: the command lines in it, and the simulator's lines that
        # repeat an argument, carry no local path
        labels = {leg_dir.parent: "<out-root>", leg_dir.parent.resolve(): "<out-root>",
                  sim: "<checkouts.atalla_sim>"}
        out_labels = {**labels, cfg.repo_root: "<repo>"}
        for prog in artifact.programs:
            cmd = self._fx_command(cfg, prog["file"], spec.limit)
            shown = "ATALLA_SIM_ROOT=<checkouts.atalla_sim> " + util.portable_command(cmd, (cfg.repo_root,), labels)
            p0 = time.time()
            if timed_out:                   # the group's wall-clock budget is spent: do not start more
                out, rc = "not run: the wall-clock limit of the group was reached", util.RC_TIMEOUT
                with open(log, "a") as f:
                    f.write("$ " + shown + "\n" + out + "\n")
            else:
                # its own session and registered as the active child, like every other step: a
                # cancel or the wall-clock limit stops the simulator together with what it started
                rc, out = util.run_captured(cmd, log, cwd=cfg.repo_root, env=env, timeout=ctx.time_left(),
                                            on_start=lambda p: ctx.active.__setitem__("proc", p), shown=shown,
                                            labels=out_labels)
                if rc == util.RC_TIMEOUT:
                    out, timed_out = ctx.deadline.message(), True
            cycles = parse_cycles(out) if rc == 0 else None
            row = {"name": prog["name"], "op": prog.get("op"), "sha256": prog["sha256"],
                   "cycles": cycles, "status": "ran" if cycles is not None else "failed",
                   "message": None if cycles is not None else failure_message(out),
                   "limit": spec.limit, "returncode": rc, "host_s": round(time.time() - p0, 3)}
            per_program.append(row)
            if cycles is None:
                failed.append(row)          # keep going: the record lists every program
            if ctx.progress:
                ctx.progress({"event": "program_done", "target": "cycle", "name": prog["name"],
                              "cycles": cycles, "status": row["status"]})
        missing = artifact.model_meta.get("missing_images") or []
        total = sum(r["cycles"] for r in per_program) if per_program and not failed and not missing else None
        sim_info = util.git_info(sim)
        meta = artifact.model_meta
        s = schema.blank_summary()
        s.update(model=spec.model, model_class=meta.get("model_class"), tag=spec.tag, scale=meta.get("scale"),
                 model_size=meta.get("model_size"), seed=meta.get("seed"), seed_requested=spec.seed,
                 flags=meta.get("flags"), timestamp_utc=started.isoformat(), cycles=total,
                 elapsed_s_wall=round(time.time() - t0, 3), emulated_layer_count=len(per_program),
                 run_returncode=0 if not failed else 1)
        s["provenance"] = {"atalla_models_sha": (util.git_info(cfg.repo_root) or {}).get("sha"),
                           "compiler_sha": ((artifact.tools.get("compiler") or {}).get("sha")),
                           "atalla_sim_sha": (sim_info or {}).get("sha")}
        if failed:
            status = "failed"
            reason = "; ".join(f"node {r['name']}: {r['message']}" for r in failed[:3])
            if len(failed) > 3:
                reason += f" (and {len(failed) - 3} more)"
        elif missing:
            status, reason = "failed", "no .in image for emulated node(s): " + ", ".join(missing)
        elif not per_program:
            status, reason = "failed", "the FX build has no emulated node"
        else:
            status, reason = "ran", None
        tools = dict(artifact.tools)
        tools["simulator"] = util.tool(sim_info, name="atalla-sim",
                                       config=f"tools/run_kernel.py default machine config, --limit {spec.limit}, "
                                              "C entry registers applied by cycle_sim/run_in_image.py")
        tools["rtl"] = None
        schema.stamp(
            s, path="fx", target="cycle", leg_status=status, leg_status_reason=reason,
            opt_level=artifact.opt_level,
            program=schema.program_block("fx-node-images", artifact.builder, linked=False,
                                         count=len(artifact.programs), sha256=artifact.sha256),
            tools=schema.tools_block(**{k: tools.get(k) for k in schema.TOOL_KEYS}),
            target_metrics=schema.target_metrics(
                "cycle", cycles=total, per_program=per_program,
                programs_run=sum(1 for r in per_program if r["status"] == "ran"),
                programs_failed=len(failed), nodes_not_simulated=meta.get("nodes_not_simulated"),
                limit=spec.limit, scope=schema.scope_per_node(len(per_program))),
            output_check=schema.output_check("not_checked", source="bench/harness/targets_cycle.py",
                                             reason=FX_NOT_CHECKED))
        s["notes"] = list(matrix.STATIC[("fx", "cycle")]["limits"])
        util.write_json(leg_dir / "config.json", {
            "run_id": leg_dir.name, "model": spec.model, "tag": spec.tag, "mode": "fx node images on atalla-sim",
            "images_from": artifact.root.name, "programs": [p["name"] for p in artifact.programs],
            "limit": spec.limit, "timestamp_utc": started.isoformat(), "notes": []})
        return LegResult("cycle", status, reason, s, None,
                         util.RC_TIMEOUT if timed_out else 0 if status == "ran" else 1,
                         round(time.time() - t0, 3))


register_target(CycleTarget())
