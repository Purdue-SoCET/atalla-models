"""MLIR path: ITaP atalla-graph (MLIR compiler) through its own ``scripts/atalla-run.sh``.

It runs existing MLIR text only: the fixture in the model registry, or ``--mlir-file``.
None of the seven benchmark models has MLIR text on this machine (export needs
torch-mlir), so they are reported as unsupported on this path.

``atalla-run.sh`` builds the ELF and runs the simulators in one command, on the MLIR
toolchain's own pinned simulators. The harness ingests the ``run_<backend>.json``
files it writes; verdicts from ``run_model.py`` are passed through unchanged, except
that a PASS which compared no output element is recorded as ``not_checked``.
The MLIR checkout is not modified: everything is written under ``--out``.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

from . import doctor, matrix, models, schema, util
from .adapters import BuildContext, BuildError, LegResult, PathAdapter, ProgramArtifact, RunSpec, Support, \
    register_path

BUILDER = "ITaP atalla-graph (MLIR) --emit=c + tools/build_elf.py"
NO_ELEMENT = "the MLIR runner reported PASS but compared no output element"
BACKEND = {"fsim": "functional", "cycle": "cycle-accurate"}


def _inputs(spec: RunSpec, root: Path) -> dict:
    """MLIR text, inputs and golden outputs for this run (fixture defaults or the --mlir-* files)."""
    if spec.mlir_file is not None:
        return {"file": spec.mlir_file, "inputs": spec.mlir_inputs, "expected": spec.mlir_expected}
    fx = models.MLIR_FIXTURES[spec.model]
    return {"file": root / fx["file"],
            "inputs": spec.mlir_inputs or root / fx["inputs"],
            "expected": spec.mlir_expected or root / fx["expected"]}


def _backend(targets: tuple[str, ...]) -> str:
    sims = [t for t in targets if t in BACKEND]
    if len(sims) == 2:
        return "both"
    return BACKEND[sims[0]] if sims else "functional"


def command(spec: RunSpec, cfg, targets: tuple[str, ...], out: Path) -> list[str]:
    root = cfg.path("checkouts.mlir")
    src = _inputs(spec, root)
    cmd = [str(root / "scripts" / "atalla-run.sh"), str(src["file"]), "--kernels", spec.mlir_kernels,
           "--backend", _backend(targets)]
    if src["inputs"] is not None:
        cmd += ["--inputs", str(src["inputs"])]
    if src["expected"] is not None:
        cmd += ["--expected", str(src["expected"])]
    return cmd + ["--out", str(out), "--limit", str(spec.limit)]


class MlirPath(PathAdapter):
    name = "mlir"
    artifact_kind = "elf"

    def supports(self, spec: RunSpec, cfg) -> Support:
        if spec.mlir_file is None and spec.model not in models.MLIR_FIXTURES:
            return Support("unsupported", False, matrix.MLIR_MODEL_REASON)
        if spec.size_args() or spec.scale is not None:
            return Support("unsupported", False, "MLIR text has fixed shapes; size arguments do not apply")
        why = doctor.missing_reason(doctor.probe_mlir(cfg))
        if why is None:
            src = _inputs(spec, cfg.path("checkouts.mlir"))
            gone = [str(k) for k, p in src.items() if p is not None and not Path(p).is_file()]
            if gone:
                why = "MLIR " + ", ".join(gone) + " file not found"
        return Support("experimental", why is None, why)

    def plan(self, spec, cfg, targets):
        return [util.quote(command(spec, cfg, targets, Path("<group>/artifacts/mlir")))
                + "    # builds the ELF and runs the MLIR toolchain's own simulators"]

    def build(self, spec: RunSpec, ctx: BuildContext, targets: tuple[str, ...]) -> ProgramArtifact:
        cfg = ctx.cfg
        root = cfg.path("checkouts.mlir")
        out = ctx.artifacts_dir / "mlir"
        cmd = command(spec, cfg, targets, out)
        ctx.log("mlir build+run: " + util.quote(cmd))
        rc = util.run_logged(cmd, ctx.group_dir / "group.log", cwd=ctx.group_dir,
                             env={**ctx.env, "PYTHONDONTWRITEBYTECODE": "1"}, timeout=ctx.time_left(),
                             on_start=lambda p: ctx.active.__setitem__("proc", p))
        kdir = out / spec.mlir_kernels
        elf = kdir / "output.elf"
        if rc == util.RC_TIMEOUT:
            raise BuildError("the MLIR runner was " + ctx.deadline.message())
        if not elf.is_file():
            raise BuildError(f"the MLIR runner produced no ELF (exit code {rc}): "
                             + util.tail(ctx.group_dir / "group.log", 3))
        manifest = util.read_json(kdir / "elf_manifest.json") or {}
        native = {t: kdir / f"run_{b}.json" for t, b in BACKEND.items() if (kdir / f"run_{b}.json").is_file()}
        # atalla-run.sh exits non-zero when a simulator run fails or misses its golden values; a
        # non-zero exit that no report explains means the runner itself stopped, and no leg is trusted
        reports = [util.read_json(p) or {} for p in native.values()]
        explained = any(r.get("passed") is False or r.get("status") not in (0, None) for r in reports)
        notes = ["runs existing MLIR text only (fixtures); none of the seven benchmark models goes "
                 "through MLIR on this machine"]
        if not any(t in BACKEND for t in targets):
            notes.append("a functional-simulator run was executed solely to obtain output.elf "
                         "(the MLIR runner has no build-only mode that links an ELF); it is not reported as a leg")
        toolchain = root / ".toolchain"
        opt = manifest.get("opt_level")
        return ProgramArtifact(
            path="mlir", kind="elf", builder=BUILDER, root=kdir,
            files={"elf": elf, "plan": out / "model.plan.json", "summary": out / f"summary_{spec.mlir_kernels}.json",
                   "out": out},
            programs=[{"name": "output.elf", "file": str(elf), "sha256": util.sha256_file(elf)}],
            sha256=util.sha256_file(elf), opt_level=None if opt is None else f"O{opt}",
            tools={"path_driver": util.tool(util.git_info(root), name=BUILDER),
                   "compiler": util.tool(util.git_info(toolchain / "aihw-ppci-compiler"), name="aihw-ppci-compiler",
                                         invocation="tools/build_elf.py: ppci api, optimize(O%s), kernels=%s"
                                                    % (opt, spec.mlir_kernels)),
                   "kernels": util.tool(util.git_info(toolchain / "atalla-kernels"), name="atalla-kernels")},
            model_meta={"model_class": Path(_inputs(spec, root)["file"]).name, "elf_bytes": elf.stat().st_size,
                        "runner_returncode": rc, "runner_rc_unexplained": rc not in (0, None) and not explained,
                        "kernels": spec.mlir_kernels,
                        "has_golden": _inputs(spec, root)["expected"] is not None},
            reference=None, native=native, notes=notes)


def summary_from_report(rep: dict, target: str) -> dict:
    """``run_<backend>.json`` of the MLIR runner -> the fields a leg summary needs."""
    count = rep.get("dynamic_packets") if target == "fsim" else rep.get("cycles")
    ran = rep.get("status") == 0 and count is not None
    outs = rep.get("outputs") or []
    passed = rep.get("passed")
    detail = "; ".join(
        f"output {o.get('index')}: host mismatches {o.get('host_bit_mismatches')}/{o.get('elements')}"
        + (f", golden mismatches {o.get('golden_bit_mismatches')}" if o.get("golden_bit_mismatches") is not None else "")
        for o in outs) or None
    def clean(o):
        return not o.get("host_bit_mismatches") and not o.get("golden_bit_mismatches")
    return {"ran": ran, "count": count, "passed": passed, "detail": detail,
            # what the verdict rests on: run_elf.py starts from "passed = status == 0" and only
            # narrows it per output, so a report without outputs says PASS having compared nothing
            "outputs_total": len(outs), "outputs_passed": sum(1 for o in outs if (o.get("elements") or 0) > 0 and clean(o)),
            "elements_compared": sum(int(o.get("elements") or 0) for o in outs),
            "reason": None if ran else f"program status {rep.get('status')}, no "
            + ("packet" if target == "fsim" else "cycle") + " count in the MLIR runner's report"}


def ingest_leg(artifact: ProgramArtifact, spec: RunSpec, ctx: BuildContext, leg_dir: Path, target: str) -> LegResult:
    """A simulator leg of an MLIR group: the result the MLIR runner already produced."""
    native = artifact.native.get(target)
    if native is None:
        raise RuntimeError(f"the MLIR runner wrote no run_{BACKEND[target]}.json: "
                           + util.tail(ctx.group_dir / "group.log", 2))
    rep = util.read_json(native) or {}
    r = summary_from_report(rep, target)
    leg_dir.mkdir(parents=True, exist_ok=True)
    log = artifact.files["out"] / f"run-{spec.mlir_kernels}-{BACKEND[target]}.log"
    if log.is_file():
        shutil.copyfile(log, leg_dir / "run.log")
    shutil.copyfile(native, leg_dir / native.name)
    s = schema.blank_summary()
    s.update(model=spec.model, model_class=artifact.model_meta.get("model_class"), tag=spec.tag,
             timestamp_utc=util.now_utc().isoformat(), run_returncode=rep.get("status"),
             elapsed_s_wall=rep.get("wall_seconds"), validate_inputs="chained (single linked ELF)",
             flags=f"kernels={spec.mlir_kernels}")
    if target == "fsim":
        s["dyn_packets"] = r["count"]
    else:
        s["cycles"] = r["count"]
    sim_sha = rep.get("functional_revision") if target == "fsim" else rep.get("sim_revision")
    s["provenance"] = {"atalla_models_sha": (util.git_info(ctx.cfg.repo_root) or {}).get("sha"),
                       "compiler_sha": rep.get("ppci_revision"), "elf_sha256": rep.get("elf_sha256"),
                       "atalla_sim_sha": rep.get("sim_revision"),
                       "functional_sim_sha": rep.get("functional_revision")}
    if r["passed"] is None:
        check = schema.output_check("not_checked", source="MLIR tools/run_model.py",
                                    reason="the MLIR runner reported no verdict")
    elif r["passed"] and r["elements_compared"] == 0:
        check = schema.output_check("not_checked", source="MLIR tools/run_model.py", reason=NO_ELEMENT,
                                    nodes_total=r["outputs_total"], nodes_passed=0)
    else:
        check = schema.output_check(
            "pass" if r["passed"] else "fail", source="MLIR tools/run_model.py (verdict passed through unchanged)",
            nodes_total=r["outputs_total"], nodes_passed=r["outputs_passed"],
            reference="golden outputs (--expected) and the scalar host reference" if artifact.model_meta.get("has_golden")
            else "the scalar host reference of the MLIR runner (no golden file given)",
            method="bit compare of the program's outputs, as counted by run_model.py",
            atol=rep.get("atol"), rtol=rep.get("rtol"),
            reason=None if r["passed"] else "run_model.py reported FAIL: " + str(r["detail"]))
    tools = dict(artifact.tools)
    tools["simulator"] = util.tool({"sha": sim_sha, "short_sha": sim_sha[:7] if sim_sha else None},
                                   name="atalla-functional-sim" if target == "fsim" else "atalla-sim",
                                   config="the MLIR toolchain's pinned checkout (.toolchain), tools/run_elf.py defaults")
    tools["rtl"] = None
    metrics = dict(dyn_packets=r["count"], programs_run=1 if r["ran"] else 0, scope=schema.SCOPE_ELF) \
        if target == "fsim" else \
        dict(cycles=r["count"], programs_run=1 if r["ran"] else 0, programs_failed=0 if r["ran"] else 1,
             nodes_not_simulated=0, limit=spec.limit, scope=schema.SCOPE_ELF)
    schema.stamp(
        s, path="mlir", target=target, leg_status="ran" if r["ran"] else "failed", leg_status_reason=r["reason"],
        opt_level=artifact.opt_level,
        program=schema.program_block("elf", artifact.builder, linked=True, count=1, sha256=artifact.sha256,
                                     nbytes=artifact.model_meta.get("elf_bytes")),
        tools=schema.tools_block(**{k: tools.get(k) for k in schema.TOOL_KEYS}),
        target_metrics=schema.target_metrics(target, **metrics), output_check=check)
    if rep.get("elf_sha256") and rep["elf_sha256"] != artifact.sha256:
        s["leg_status"], s["leg_status_reason"] = "failed", "the MLIR runner's report is for a different ELF"
    elif artifact.model_meta.get("runner_rc_unexplained"):
        s["leg_status"] = "failed"
        s["leg_status_reason"] = ("scripts/atalla-run.sh exited %s although no simulator report shows a failed "
                                  "run or a failed check" % artifact.model_meta.get("runner_returncode"))
    s["notes"] = ["result ingested from the MLIR runner's own simulator run (not re-simulated by the harness)",
                  "no per-layer metrics on the MLIR path"]
    util.write_json(leg_dir / "config.json", {
        "run_id": leg_dir.name, "model": spec.model, "tag": spec.tag, "mode": "MLIR-built ELF, MLIR runner's simulators",
        "kernels": spec.mlir_kernels, "report": native.name, "timestamp_utc": s["timestamp_utc"], "notes": []})
    return LegResult(target, s["leg_status"], s["leg_status_reason"], s, None, rep.get("status"),
                     rep.get("wall_seconds"))


register_path(MlirPath())
