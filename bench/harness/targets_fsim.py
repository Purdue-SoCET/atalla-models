"""Functional-simulator target."""
from __future__ import annotations

from pathlib import Path

from . import doctor, matrix, util
from .adapters import BuildContext, LegResult, PathAdapter, ProgramArtifact, RunSpec, Support, TargetAdapter, \
    register_target


class FsimTarget(TargetAdapter):
    name = "fsim"

    def supports(self, path: PathAdapter, spec: RunSpec, cfg) -> Support:
        row = matrix.STATIC[(path.name, self.name)]
        why = None
        if path.name == "elf":
            why = doctor.missing_reason(doctor.probe_elf_fsim(cfg))
        return Support(row["level"], why is None, why, tuple(row["limits"]))

    def plan(self, path, spec, cfg):
        if path.name == "fx":
            return ["# fsim leg: the result of the build above (run_graph.py validate already ran it)"]
        if path.name == "elf":
            from . import paths_elf
            return [util.quote(paths_elf.leg_command(spec, cfg, "functional", Path("<leg dir elf-fsim>"),
                                                     Path("<group>/artifacts/work")))]
        return ["# fsim leg: ingest run_functional.json written by the MLIR runner"]

    def run(self, artifact: ProgramArtifact, spec: RunSpec, ctx: BuildContext, leg_dir: Path) -> LegResult:
        if artifact.path == "fx":
            # run_graph.py validate already executed every node on the functional simulator
            # while building; ingest that result instead of simulating a second time.
            native = artifact.native["fsim"]
            summary = util.read_json(native / "summary.json")
            if summary is None:
                raise RuntimeError(f"no summary.json in {native.name}")
            summary.setdefault("notes", []).append(
                "fsim leg: result of the FX build itself (run_graph.py validate emulates each node "
                "while emitting it); the simulator was not run a second time")
            return LegResult("fsim", summary.get("leg_status", "failed"), summary.get("leg_status_reason"),
                             summary, None, artifact.model_meta.get("run_returncode"),
                             summary.get("elapsed_s_wall"))
        if artifact.path == "elf":
            from . import paths_elf
            return paths_elf.run_leg(artifact, spec, ctx, leg_dir, "functional")
        from . import paths_mlir
        return paths_mlir.ingest_leg(artifact, spec, ctx, leg_dir, "fsim")


register_target(FsimTarget())
