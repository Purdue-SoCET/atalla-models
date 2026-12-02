"""FX path: atalla-graph/run_graph.py, driven through bench/run_benchmark.py.

run_graph.py's validate mode emits each node's program *and* runs it on the
functional simulator in one pass, so the build already produced the fsim
result. The artifact records that under ``native["fsim"]``; the fsim target
ingests it instead of simulating again.
"""
from __future__ import annotations

import json
import shlex
import threading
import time
from pathlib import Path

from . import config as _config, doctor, models, util
from .adapters import BuildContext, BuildError, PathAdapter, ProgramArtifact, RunSpec, Support, register_path

BUILDER = "atalla-graph/run_graph.py --mode validate"
EMULATED = ("emulator", "emu", "atalla")


def _forward_progress(src: Path, sink, stop: threading.Event) -> None:
    """Copy run_graph.py's progress events into the group's stream. Its own
    ``start`` / ``done`` / ``error`` are renamed (``fx_start`` ...) because the
    group emits the only terminal event, after every leg has finished."""
    pos, buf = 0, ""
    while True:
        finished = stop.is_set()
        if src.exists():
            with open(src, "r", errors="replace") as f:
                f.seek(pos)
                chunk = f.read()
                pos = f.tell()
            buf += chunk
            *lines, buf = buf.split("\n")
            for line in lines:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("event") in ("start", "done", "error"):
                    ev = {**ev, "event": "fx_" + ev["event"]}
                sink(ev)
        if finished:
            return
        time.sleep(0.2)


class FxPath(PathAdapter):
    name = "fx"
    artifact_kind = "fx-node-images"

    def supports(self, spec: RunSpec, cfg) -> Support:
        if spec.model not in models.FX_MODELS:
            return Support("unsupported", False,
                           f"{spec.model} is not an FX model (run_graph.py --model takes: "
                           + ", ".join(models.FX_MODELS) + ")")
        bad = [k for k in spec.size_args() if k not in models.SIZE_PARAMS[spec.model]]
        if bad:
            return Support("unsupported", False,
                           f"run_graph.py has no --{' / --'.join(bad)} for model {spec.model}")
        if spec.mlir_file is not None:
            return Support("unsupported", False, "--mlir-file belongs to the mlir path")
        why = doctor.missing_reason(doctor.probe_fx(cfg))
        return Support("supported", why is None, why)

    def _command(self, spec: RunSpec, cfg, run_dir: Path, progress: Path | None) -> list[str]:
        py = cfg.get("python.default")
        cmd = [py, str(cfg.repo_root / "bench" / "run_benchmark.py"), "--model", spec.model,
               "--tag", spec.tag, "--run-dir", str(run_dir), "--python", py]
        if spec.scale is not None:
            cmd += ["--scale", str(spec.scale)]
        if spec.seed is not None:
            cmd += ["--seed", str(spec.seed)]
        for k, v in spec.env.items():
            cmd += ["--env", f"{k}={v}"]
        extra = [f"--{k}={v}" for k, v in spec.size_args().items()]
        if spec.strict is True:
            extra.append("--strict-end")
        elif spec.strict is False:
            extra.append("--relaxed-end")
        if spec.overrides is not None:
            extra.append(f"--overrides={spec.overrides}")
        if progress is not None:
            extra.append(f"--progress-jsonl={progress}")
        extra += list(spec.fx_args)
        if extra:
            cmd.append("--extra-args=" + " ".join(shlex.quote(x) for x in extra))
        return cmd

    def plan(self, spec, cfg, targets):
        d = "<leg dir fx-fsim>" if "fsim" in targets else "<group>/artifacts/fx-validate"
        return [util.quote(self._command(spec, cfg, Path(d), None))
                + "    # builds every node's program and runs it on the functional simulator"]

    def build(self, spec: RunSpec, ctx: BuildContext, targets: tuple[str, ...]) -> ProgramArtifact:
        cfg = ctx.cfg
        run_dir = ctx.leg_dir("fsim") if "fsim" in targets else ctx.artifacts_dir / "fx-validate"
        progress = ctx.artifacts_dir / "fx-progress.jsonl" if ctx.progress else None
        cmd = self._command(spec, cfg, run_dir, progress)
        ctx.log("fx build: " + util.quote(cmd))
        stop, thread = threading.Event(), None
        if progress is not None:
            thread = threading.Thread(target=_forward_progress, args=(progress, ctx.progress, stop), daemon=True)
            thread.start()
        try:
            rc = util.run_logged(cmd, ctx.group_dir / "group.log", cwd=cfg.repo_root,
                                 env=_config.fx_env(cfg, ctx.env), timeout=ctx.time_left(),
                                 on_start=lambda p: ctx.active.__setitem__("proc", p))
        finally:
            stop.set()
            if thread is not None:
                thread.join(timeout=5)
        if rc == util.RC_TIMEOUT:
            raise BuildError("run_graph.py was " + ctx.deadline.message())
        summary = util.read_json(run_dir / "summary.json")
        metrics = util.read_json(run_dir / "metrics.json")
        if not summary or not metrics or not metrics.get("kernel_metrics"):
            raise BuildError(f"run_graph.py produced no usable metrics.json (exit code {rc}): "
                             + (util.tail(run_dir / "run.log", 3) or util.tail(ctx.group_dir / "group.log", 3)))
        verdict = (summary.get("output_check") or {}).get("verdict")
        if rc != 0 and verdict != "fail":
            # run_graph.py exits non-zero on a strict miss (verdict fail). Any other non-zero exit
            # means it stopped early: the node programs on disk may be an incomplete set.
            raise BuildError(f"run_graph.py exited {rc} without a fail verdict that explains it: "
                             + (util.tail(run_dir / "run.log", 3) or util.tail(ctx.group_dir / "group.log", 3)))
        programs, missing = [], []
        for row in summary.get("layers") or []:
            if str(row.get("backend", "")).lower() not in EMULATED:
                continue
            image = run_dir / "out" / f"{row['node']}.in"
            if not image.is_file():
                missing.append(row["node"])
                continue
            programs.append({"name": row["node"], "file": str(image), "sha256": util.sha256_file(image),
                             "op": row.get("op"), "shape": row.get("shape")})
        notes = []
        if missing:
            notes.append("no .in image found for emulated node(s): " + ", ".join(missing))
        if "fsim" not in targets:
            notes.append("run_graph.py validate ran every node on the functional simulator to build the "
                         "programs; that run is kept under artifacts/fx-validate, not reported as a leg")
        return ProgramArtifact(
            path="fx", kind="fx-node-images", builder=BUILDER, root=run_dir,
            files={"images_dir": run_dir / "out", "summary": run_dir / "summary.json"},
            programs=programs, sha256=util.images_sha256(programs), opt_level=summary.get("opt_level"),
            tools=dict(summary.get("tools") or {}),
            model_meta={"model_class": summary.get("model_class"), "model_size": summary.get("model_size"),
                        "scale": summary.get("scale"), "seed": summary.get("seed"),
                        "flags": summary.get("flags"),
                        "nodes_not_simulated": (summary.get("coverage_numpy") or 0)
                        + (summary.get("coverage_passthrough") or 0),
                        "run_returncode": rc, "missing_images": missing},
            reference=None, native={"fsim": run_dir}, notes=notes)


register_path(FxPath())
