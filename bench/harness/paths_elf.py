"""Shared ELF path: one linked ELF per model, built by ITaP atalla-inference.

The build is ``bench/inference/sb_stack_runner.py --backends none --dump-tensors``
(atalla-inference's own ``build_model.build`` plus the PyTorch reference values).
The simulator legs go through ``bench/inference/run_inference_benchmark.py``, which
builds the ELF again (upstream ``verify_model.verify`` rebuilds it anyway); each
leg's ELF SHA-256 must equal the group artifact's or the leg fails.

The external checkout is never modified: no ``--link-submodules``, no bytecode.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

from . import doctor, matrix, models, tensors as T, util
from .adapters import BuildContext, BuildError, LegResult, PathAdapter, ProgramArtifact, RunSpec, Support, \
    register_path

BUILDER = "atalla-inference build_model.py"
DEFAULT_SCALE, DEFAULT_SEED = 0.01, 42         # atalla-inference's own defaults
BACKEND_TARGET = {"functional": "fsim", "cycle-accurate": "cycle"}


def _roots(cfg) -> dict:
    inf = cfg.path("checkouts.atalla_inference")
    return {"inference": inf, "kernels": inf / "atalla-kernels", "compiler": inf / "aihw-ppci-compiler",
            "functional": inf / "atalla-functional-sim", "sim": cfg.path("checkouts.atalla_sim")}


def _env(ctx_env: dict) -> dict:
    env = dict(ctx_env)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def build_command(spec: RunSpec, cfg, work: Path) -> list[str]:
    r = _roots(cfg)
    return [cfg.get("python.elf"), str(cfg.repo_root / "bench" / "inference" / "sb_stack_runner.py"),
            "--inference-root", str(r["inference"]), "--sim-root", str(r["sim"]),
            "--functional-root", str(r["functional"]), "--model", spec.model,
            "--scale", str(DEFAULT_SCALE if spec.scale is None else spec.scale),
            "--seed", str(DEFAULT_SEED if spec.seed is None else spec.seed),
            "--backends", "none", "--dump-tensors", "--work-dir", str(work), "--raw-dir", str(work / "raw")]


def leg_command(spec: RunSpec, cfg, backend: str, leg_dir: Path, work_root: Path) -> list[str]:
    r = _roots(cfg)
    cmd = [cfg.get("python.default"), str(cfg.repo_root / "bench" / "inference" / "run_inference_benchmark.py"),
           "--atalla-inference-root", str(r["inference"]), "--atalla-kernels-root", str(r["kernels"]),
           "--compiler-root", str(r["compiler"]), "--functional-sim-root", str(r["functional"]),
           "--atalla-sim-root", str(r["sim"]), "--model", spec.model,
           "--scale", str(DEFAULT_SCALE if spec.scale is None else spec.scale),
           "--seed", str(DEFAULT_SEED if spec.seed is None else spec.seed),
           "--atol", str(spec.atol), "--rtol", str(spec.rtol), "--limit", str(spec.limit),
           "--backends", backend, "--expect", "none", "--tag", spec.tag, "--run-dir", str(leg_dir),
           "--work-root", str(work_root), "--python", cfg.get("python.elf"), "--dump-tensors"]
    if sim_is_not_the_slot(cfg):
        # The configured atalla-sim is not atalla-inference's own atalla-sim directory. The stack
        # runner refuses that unless told to go on; run_leg() then puts the difference on the leg's
        # line and in the group's notes, so the substitution is visible without opening a summary.
        cmd.append("--allow-sha-mismatch")
    return cmd


def sim_is_not_the_slot(cfg) -> bool:
    r = _roots(cfg)
    slot = r["inference"] / "atalla-sim"
    return r["sim"] is not None and (not slot.exists() or slot.resolve() != r["sim"].resolve())


def pin_notes(summary: dict) -> list[str]:
    """What the stack runner recorded about a simulator that is not the commit atalla-inference pins."""
    out = []
    for n in summary.get("notes") or []:
        n = str(n)
        if n.startswith("ALLOWED MISMATCH") or ("differs from atalla-inference's pin" in n
                                                and n.startswith(("atalla_sim", "functional_sim"))):
            out.append(n)
    return out


class ElfPath(PathAdapter):
    name = "elf"
    artifact_kind = "elf"

    def supports(self, spec: RunSpec, cfg) -> Support:
        if spec.model not in models.ELF_MODELS_ALL:
            return Support("unsupported", False, f"{spec.model} is not an atalla-inference model")
        if spec.size_args():
            return Support("unsupported", False, matrix.ELF_SIZE_REASON)
        if spec.mlir_file is not None:
            return Support("unsupported", False, "--mlir-file belongs to the mlir path")
        why = doctor.missing_reason(doctor.probe_elf(cfg))
        if why is None:
            listed = models.elf_models(cfg)
            if listed is None:
                why = "MODEL_NAMES could not be read from the atalla-inference checkout's atalla-graph/run_schedule.py"
            elif spec.model not in listed:
                why = (f"this atalla-inference checkout lists only {', '.join(listed)}; "
                       + matrix.ELF_BRANCH_HINT)
        return Support("supported", why is None, why)

    def plan(self, spec, cfg, targets):
        return [util.quote(build_command(spec, cfg, Path("<group>/artifacts/elf")))
                + "    # cwd: the atalla-inference checkout; builds the ELF and the PyTorch reference tensors"]

    def build(self, spec: RunSpec, ctx: BuildContext, targets: tuple[str, ...]) -> ProgramArtifact:
        cfg = ctx.cfg
        r = _roots(cfg)
        work = ctx.artifacts_dir / "elf"
        cmd = build_command(spec, cfg, work)
        ctx.log("elf build: " + util.quote(cmd))
        rc = util.run_logged(cmd, ctx.group_dir / "group.log", cwd=r["inference"], env=_env(ctx.env),
                             timeout=ctx.time_left(), on_start=lambda p: ctx.active.__setitem__("proc", p))
        elf = work / "build" / "output.elf"
        meta = util.read_json(work / "raw" / "sb_runner_meta.json") or {}
        if rc == util.RC_TIMEOUT:
            raise BuildError("the atalla-inference build was " + ctx.deadline.message())
        if rc != 0 or not elf.is_file():
            raise BuildError(f"atalla-inference build failed (exit code {rc}): "
                             + util.tail(ctx.group_dir / "group.log", 3))
        sha = util.sha256_file(elf)
        if meta.get("elf_sha256") and meta["elf_sha256"] != sha:
            raise BuildError("the ELF on disk does not match the SHA-256 the build recorded")
        reference = work / "raw" / "sb_reference_tensors.json"
        notes = []
        if not reference.is_file():
            notes.append("no reference tensor file was produced; output checks that need it are not_checked")
        opt = meta.get("compiler_opt_level")
        infos = {k: util.git_info(v) for k, v in r.items()}
        return ProgramArtifact(
            path="elf", kind="elf", builder=BUILDER, root=work / "build",
            files={"elf": elf, "tensor_manifest": work / "build" / "tensor_manifest.json",
                   "kernel_manifest": work / "build" / "kernel_manifest.json", "raw": work / "raw"},
            programs=[{"name": "output.elf", "file": str(elf), "sha256": sha}], sha256=sha,
            opt_level=None if opt is None else f"O{opt}",
            tools={"path_driver": util.tool(infos["inference"], name=BUILDER),
                   "compiler": util.tool(infos["compiler"], name="aihw-ppci-compiler",
                                         invocation=meta.get("compiler_policy")),
                   "kernels": util.tool(infos["kernels"], name="atalla-kernels")},
            model_meta={"model_class": meta.get("model_class"), "input_shape": meta.get("input_shape"),
                        "elf_bytes": elf.stat().st_size,
                        "scale": DEFAULT_SCALE if spec.scale is None else spec.scale,
                        "seed": DEFAULT_SEED if spec.seed is None else spec.seed},
            reference=reference if reference.is_file() else None, native={}, notes=notes)


def run_leg(artifact: ProgramArtifact, spec: RunSpec, ctx: BuildContext, leg_dir: Path, backend: str) -> LegResult:
    """One simulator leg of an ELF group through run_inference_benchmark.py."""
    cfg = ctx.cfg
    target = BACKEND_TARGET[backend]
    cmd = leg_command(spec, cfg, backend, leg_dir, ctx.artifacts_dir / "work")
    ctx.log(f"elf {target} leg: " + util.quote(cmd))
    t0 = time.time()
    rc = util.run_logged(cmd, ctx.group_dir / "group.log", cwd=cfg.repo_root, env=_env(ctx.env),
                         timeout=ctx.time_left(), on_start=lambda p: ctx.active.__setitem__("proc", p))
    summary = util.read_json(leg_dir / "summary.json")
    if summary is None:
        if rc == util.RC_TIMEOUT:
            raise RuntimeError("run_inference_benchmark.py was " + ctx.deadline.message())
        raise RuntimeError(f"run_inference_benchmark.py wrote no summary.json (exit code {rc}): "
                           + util.tail(ctx.group_dir / "group.log", 3))
    status, reason = summary.get("leg_status", "failed"), summary.get("leg_status_reason")
    leg_sha = (summary.get("program") or {}).get("sha256")
    if status == "ran" and leg_sha != artifact.sha256:
        status = "failed"
        reason = (f"the leg rebuilt a different ELF ({str(leg_sha)[:12]}) than the group artifact "
                  f"({str(artifact.sha256)[:12]}); the results are not of the same program")
    tensors = None
    src = leg_dir / "raw" / f"sb_tensors.{backend}.json"
    if src.is_file():
        tensors = leg_dir / "tensors.json"
        shutil.copyfile(src, tensors)
        # the upstream reader produced the logical values; ours must decode the same raw DRAM
        bad = T.layout_disagreements(T.load(tensors))
        if bad:
            summary.setdefault("notes", []).append(
                "bench/harness/tensors.py decodes the tile layout differently from atalla-inference's "
                "read_tensor for node(s) " + ", ".join(bad) + "; RTL output checks of this model are suspect")
    if summary.get("scale") is None:
        summary["scale"] = artifact.model_meta.get("scale")
    return LegResult(target, status, reason, summary, tensors, rc, round(time.time() - t0, 3),
                     notes=pin_notes(summary))


register_path(ElfPath())
