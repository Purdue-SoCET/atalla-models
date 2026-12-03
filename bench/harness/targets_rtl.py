"""RTL target: the Verilator build of the ``system_tb`` testbench, in Docker.

Only linked ELFs run here (converted with the RTL repository's own
``tb/elf/elf2mem.py``). The harness never pulls an image and never builds the
RTL: both are probed and reported by ``doctor``. Docker only in v1.

What the testbench gives: a cycle count (reset release to D-cache flush), AXI
burst counts, and a memory dump over the image's ranges. It dumps no register
state, so the program's exit status is not observable; the output check reads
the reference tensors' DRAM regions from the dump.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import time
from pathlib import Path

from . import doctor, matrix, schema, tensors as T, util
from .adapters import BuildContext, LegResult, PathAdapter, ProgramArtifact, RunSpec, Support, TargetAdapter, \
    register_target

HALT_RE = re.compile(r"Halted and flushed after (\d+) cycles")
WALL_RE = re.compile(r"walltime ([\d.]+) s")
VERILATOR_RE = re.compile(r"Verilator (\d+\.\d+)")
STACK_BASE = doctor.RTL_STACK_BASE
STACK_RANGE = doctor.RTL_STACK_RANGE
MEMORY_MODEL = matrix.RTL_MEMORY_MODEL
NO_FIT = "image does not fit the 4 MB RTL memory map"
MLIR_NOT_CHECKED = ("no reference tensor file for MLIR programs in v1 (one manual check exists: outputs at "
                    "plan.json offset equal the golden)")


def parse_ranges(text: str) -> list[tuple[int, int]]:
    out = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            out.append((int(parts[0], 16), int(parts[1], 16)))
    return out


def fits(ranges: list[tuple[int, int]]) -> bool:
    """True when the image ends at or below the stack region the harness appends."""
    return bool(ranges) and max(hi for _, hi in ranges) <= STACK_BASE


def parse_log(text: str) -> dict:
    """What the testbench and Verilator print. AXI lines are kept as raw strings."""
    halt = HALT_RE.search(text)
    wall = WALL_RE.search(text)
    ver = VERILATOR_RE.search(text)
    axi = next((l.strip() for l in text.splitlines() if l.strip().startswith("AXI:")), None)
    by_master = next((l.strip() for l in text.splitlines() if l.strip().startswith("AXI bursts by master")), None)
    return {"cycles": int(halt.group(1)) if halt else None,
            "timed_out": "TIMEOUT" in text,
            "axi_model_error": "AXI MODEL ERROR" in text,
            "verilator_wall_s": float(wall.group(1)) if wall else None,
            "verilator": ver.group(1) if ver else None,
            "axi_summary": axi, "axi_by_master": by_master}


def container_name() -> str:
    return f"atalla-bench-rtl-{os.getpid()}"


def binary_facts(rtl: Path, binary: Path) -> tuple[dict, list[str]]:
    """What ties a result to the testbench binary that produced it: its SHA-256 and
    modification time, plus notes when the checkout does not describe it. The binary is
    prebuilt; the checkout's HEAD is only where it sits, not proof of what it was built from."""
    facts = {"binary_sha256": None, "binary_mtime_utc": None}
    notes = ["tools.rtl.sha is the HEAD of the RTL checkout the prebuilt testbench sits in; the binary "
             "itself is identified by tools.rtl.binary_sha256"]
    try:
        st = binary.stat()
        facts["binary_sha256"] = util.sha256_file(binary)
        facts["binary_mtime_utc"] = _dt.datetime.fromtimestamp(st.st_mtime, _dt.timezone.utc).isoformat()
    except OSError:
        notes.append("the testbench binary could not be read to fingerprint it")
        return facts, notes
    head_time = util.git(rtl, "log", "-1", "--format=%ct")
    if head_time and head_time.isdigit() and st.st_mtime < int(head_time):
        notes.append("the testbench binary is older than the RTL checkout's HEAD commit: it was not built "
                     "from the commit recorded in tools.rtl.sha")
    if (util.git_info(rtl) or {}).get("dirty"):
        notes.append("the RTL checkout has uncommitted changes to tracked files: tools.rtl.sha does not "
                     "fully describe the source the binary was built from")
    return facts, notes


def docker_command(cfg, leg_dir: Path, timeout_cycles: int, name: str) -> list[str]:
    binary = "/rtl/" + str(cfg.get("rtl.binary")).lstrip("/")
    inner = (f"{binary} +memfile=/out/prog.hex +dumpfile=/out/rtl.dump +ranges=/out/prog.ranges "
             f"+timeout={int(timeout_cycles)}")
    return ["docker", "run", "--rm", "--name", name, "--stop-timeout", "1",
            "-v", f"{cfg.get('checkouts.rtl')}:/rtl:ro", "-v", f"{leg_dir}:/out", "-w", "/out",
            "--entrypoint", "bash", cfg.get("rtl.docker_image"), "-c", inner]


class RtlTarget(TargetAdapter):
    name = "rtl"

    def supports(self, path: PathAdapter, spec: RunSpec, cfg) -> Support:
        row = matrix.STATIC[(path.name, self.name)]
        if row["level"] == "unsupported":
            return Support("unsupported", False, row["limits"][0])
        probes = doctor.probe_rtl(cfg)
        why = doctor.missing_reason(probes)
        return Support(row["level"], why is None, why, tuple(row["limits"]) + doctor.warnings(probes))

    def plan(self, path, spec, cfg):
        return [f"{cfg.get('python.default')} <checkouts.rtl>/tb/elf/elf2mem.py <group>/artifacts/.../output.elf "
                "-o <leg dir>/prog    # then the stack range is appended to prog.ranges",
                util.quote(docker_command(cfg, Path("<leg dir>"), spec.rtl_timeout_cycles, container_name()))]

    def run(self, artifact: ProgramArtifact, spec: RunSpec, ctx: BuildContext, leg_dir: Path) -> LegResult:
        if artifact.kind != "elf":
            raise RuntimeError(matrix.FX_RTL_REASON)
        cfg = ctx.cfg
        rtl = cfg.path("checkouts.rtl")
        leg_dir = leg_dir.resolve()
        leg_dir.mkdir(parents=True, exist_ok=True)
        started, t0 = util.now_utc(), time.time()
        log = leg_dir / "run.log"
        notes: list[str] = []
        parsed: dict = {"cycles": None, "timed_out": False, "axi_model_error": False,
                        "verilator_wall_s": None, "verilator": None, "axi_summary": None, "axi_by_master": None}
        status, reason, dump_bytes, tensors_path = "failed", None, None, None
        check = None
        docker_wall_s = None
        timed_out_wall = False
        elf = artifact.files["elf"]

        # run.log and rtl.log are written here, not by a driver: their command lines carry no local path
        labels = {rtl: "<checkouts.rtl>", cfg.get("checkouts.rtl"): "<checkouts.rtl>", leg_dir: "<leg dir>",
                  ctx.group_dir.resolve(): "<group>", ctx.group_dir: "<group>"}
        # "-o prog" is relative to the leg directory (the cwd), so elf2mem's "wrote ..." line names no local path
        cmd = [cfg.get("python.default"), rtl / "tb" / "elf" / "elf2mem.py", elf, "-o", "prog"]
        rc = util.run_logged(cmd, log, cwd=leg_dir, env={**ctx.env, "PYTHONDONTWRITEBYTECODE": "1"},
                             timeout=ctx.time_left(), on_start=lambda p: ctx.active.__setitem__("proc", p),
                             shown=util.portable_command(cmd, (cfg.repo_root,), labels))
        ranges_file = leg_dir / "prog.ranges"
        if rc == util.RC_TIMEOUT:
            reason, timed_out_wall = "elf2mem.py was " + ctx.deadline.message(), True
        elif rc != 0 or not ranges_file.is_file() or not (leg_dir / "prog.hex").is_file():
            reason = f"elf2mem.py failed (exit code {rc}): " + util.tail(log, 2)
        else:
            ranges = parse_ranges(ranges_file.read_text())
            if not fits(ranges):
                reason = NO_FIT + f" (image ends at 0x{max(hi for _, hi in ranges):x}, the stack starts at 0x{STACK_BASE:x})"
            else:
                with open(ranges_file, "a") as f:
                    f.write(STACK_RANGE + "\n")
                name = container_name()
                cmd = docker_command(cfg, leg_dir, spec.rtl_timeout_cycles, name)
                ctx.active["container"] = name
                left = ctx.time_left()
                ctx.say(f"rtl   started: docker container {name} (image {cfg.get('rtl.docker_image')}), "
                        f"+timeout={spec.rtl_timeout_cycles} cycles, wall-clock limit "
                        + (f"{left:.0f} s" if left else "none"))
                if ctx.progress:
                    ctx.progress({"event": "rtl_container", "target": "rtl", "name": name, "wall_limit_s": left})
                d0 = time.time()
                try:
                    rc = util.run_logged(cmd, leg_dir / "rtl.log", timeout=left,
                                         on_start=lambda p: ctx.active.__setitem__("proc", p),
                                         shown=util.quote(util.relabel(cmd, labels)))
                    if rc == util.RC_TIMEOUT:
                        # killing the docker client does not stop the container: stop ours, by its name
                        timed_out_wall = True
                        cfg.runner(["docker", "kill", name], timeout=10.0)
                finally:
                    ctx.active.pop("container", None)
                docker_wall_s = round(time.time() - d0, 3)
                text = (leg_dir / "rtl.log").read_text(errors="replace")
                with open(log, "a") as f:
                    f.write(text)
                parsed = parse_log(text)
                if timed_out_wall:
                    reason = "the docker step was " + ctx.deadline.message()
                elif parsed["axi_model_error"]:
                    reason = "memory model too small; RTL build lacks the 4 MB DDR patch?"
                elif parsed["timed_out"]:
                    reason = f"RTL testbench timed out after {spec.rtl_timeout_cycles} cycles without reaching halt"
                elif parsed["cycles"] is None:
                    reason = f"no 'Halted and flushed' line (docker exit code {rc}): " + util.tail(leg_dir / "rtl.log", 2)
                else:
                    status = "ran"

        if status == "ran":
            dump = leg_dir / "rtl.dump"
            if not dump.is_file():
                check = schema.output_check("not_checked", source="bench/harness/targets_rtl.py",
                                            reason="the testbench wrote no memory dump")
            else:
                mem = T.read_system_tb_dump(dump)
                dump_bytes = mem.nbytes
                if artifact.reference is None:
                    why = MLIR_NOT_CHECKED if artifact.path == "mlir" else \
                        "the build produced no reference tensor file"
                    check = schema.output_check("not_checked", source="bench/harness/targets_rtl.py", reason=why)
                else:
                    ref = T.load(artifact.reference)
                    try:
                        actual = T.from_memory(mem, ref, "RTL memory dump (system_tb +dumpfile) after halt",
                                               artifact.sha256)
                    except KeyError as e:
                        check = schema.output_check("not_checked", source="bench/harness/targets_rtl.py",
                                                    reason=f"a reference tensor is outside the dumped ranges: {e}")
                    else:
                        tensors_path = leg_dir / "tensors.json"
                        tensors_path.write_text(json.dumps(actual) + "\n")
                        xs = T.unknown_bytes(actual)
                        if xs:
                            notes.append("the RTL dump has unknown ('x') bytes inside %d tensor region(s) "
                                         "(%d bytes): those tensors fail the output check and every "
                                         "cross-check" % (len(xs), sum(xs.values())))
                        res = T.check_against_reference(actual, ref, spec.atol, spec.rtol)
                        check = schema.output_check(
                            res["verdict"], source="bench/harness/tensors.py check_against_reference",
                            reference="PyTorch bfloat16 activations of the traced graph (the group's reference tensors)",
                            method="per node, |actual - expected| <= atol + rtol * |expected| on values read "
                                   "from the RTL memory dump",
                            atol=spec.atol, rtol=spec.rtol, nodes_total=res["nodes_total"],
                            nodes_passed=res["nodes_passed"], failing_nodes=res["failing_nodes"],
                            final_cosine=res["final_cosine"], reason=res["reason"])
        if check is None:
            check = schema.output_check("not_checked", source="bench/harness/targets_rtl.py",
                                        reason="the RTL run did not finish")

        info = util.git_info(rtl) or {}
        rc_img, image_id = cfg.runner(["docker", "image", "inspect", "--format", "{{.Id}}",
                                       cfg.get("rtl.docker_image")], timeout=10.0)
        patched = not any("DDR patch" in w for w in doctor.warnings(doctor.probe_rtl(cfg)))
        facts, binary_notes = binary_facts(rtl, rtl / str(cfg.get("rtl.binary")))
        notes += binary_notes
        tools = dict(artifact.tools)
        tools["simulator"] = None
        tools["rtl"] = {"sha": info.get("sha"), "short_sha": info.get("short_sha"), "dirty": info.get("dirty"),
                        "verilator": parsed["verilator"], "docker_image": cfg.get("rtl.docker_image"),
                        "image_id": image_id.strip() if rc_img == 0 else None,
                        "testbench": "system_tb (" + Path(str(cfg.get("rtl.binary"))).name + "), prebuilt",
                        **facts,
                        "memory_model": MEMORY_MODEL if patched else
                        "behavioural DDR model; `MEM_BYTES = 1 << 22` was not found in the RTL build script, "
                        "so the binary may use the 64 KB model (the binary itself is not inspected)"}
        meta = artifact.model_meta
        s = schema.blank_summary()
        s.update(model=spec.model, model_class=meta.get("model_class"), tag=spec.tag, scale=meta.get("scale"),
                 seed=meta.get("seed"), seed_requested=spec.seed, timestamp_utc=started.isoformat(),
                 elapsed_s_wall=round(time.time() - t0, 3), run_returncode=rc,
                 final_cosine=check.get("final_cosine"),
                 validate_inputs="chained (single linked ELF)")
        s["provenance"] = {"atalla_models_sha": (util.git_info(cfg.repo_root) or {}).get("sha"),
                           "rtl_sha": info.get("sha"), "elf_sha256": artifact.sha256}
        schema.stamp(
            s, path=artifact.path, target="rtl", leg_status=status, leg_status_reason=reason,
            opt_level=artifact.opt_level,
            program=schema.program_block("elf", artifact.builder, linked=True, count=1, sha256=artifact.sha256,
                                         nbytes=meta.get("elf_bytes")),
            tools=schema.tools_block(**{k: tools.get(k) for k in schema.TOOL_KEYS}),
            target_metrics=schema.target_metrics(
                "rtl", cycles=parsed["cycles"] if status == "ran" else None, timed_out=parsed["timed_out"],
                timeout_cycles=spec.rtl_timeout_cycles, verilator_wall_s=parsed["verilator_wall_s"],
                docker_wall_s=docker_wall_s,
                axi_summary=parsed["axi_summary"], axi_by_master=parsed["axi_by_master"],
                dump_bytes=dump_bytes, scope=schema.SCOPE_ELF),
            output_check=check)
        s["notes"] = notes + [
            "RTL cycles are in target_metrics.rtl.cycles; top-level cycles stays null (atalla-sim only)",
            MEMORY_MODEL + "; Verilator in Docker",
            "no register state is dumped: the program's exit status is not observable on RTL",
            "docker_wall_s is the wall time of the whole `docker run` step (container start included); "
            "verilator_wall_s is what Verilator printed for the simulation alone"]
        util.write_json(leg_dir / "config.json", {
            "run_id": leg_dir.name, "model": spec.model, "tag": spec.tag, "mode": "linked ELF on the RTL testbench",
            "elf_sha256": artifact.sha256, "rtl_timeout_cycles": spec.rtl_timeout_cycles,
            "docker_image": cfg.get("rtl.docker_image"), "timestamp_utc": started.isoformat(), "notes": []})
        return LegResult("rtl", status, reason, s, tensors_path,
                         util.RC_TIMEOUT if timed_out_wall else rc if status == "ran" else 1,
                         round(time.time() - t0, 3))


register_target(RtlTarget())
