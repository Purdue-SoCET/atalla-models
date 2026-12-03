"""summary.json schema 1.4: the eleven keys the unified harness adds to 1.3.

Stdlib only. ``bench/run_benchmark.py`` (FX + functional sim) and
``bench/inference/sb_ingest.py`` (ELF legs) write these keys themselves; the
other legs start from :func:`blank_summary`. Field table: docs/benchmark_metrics.md.
"""
from __future__ import annotations

SCHEMA_VERSION = "1.4"

RETIRED_CLASSES = [
    "branch_control", "sdma", "scalar_mem", "scalar_alu",
    "vector_mem", "vector_alu", "gemm_systolic", "move_convert",
]

# Top-level keys of schema 1.3, in the order bench/run_benchmark.py writes them.
V13_KEYS = [
    "schema_version", "run_id", "model", "model_class", "tag", "scale", "model_size", "seed",
    "seed_requested", "validate_inputs", "flags", "timestamp_utc", "strict_pass",
    "strict_fail_reasons", "strict_enforced", "verdict", "run_returncode", "final_cosine",
    "rel_l2", "rel_max", "max_abs_error", "sched_packets", "sched_slots_filled", "dyn_packets",
    "dyn_packets_non_nop", "retired_instructions", "static_fill", "dynamic_fill",
    "sched_slot_histogram", "sched_packets_empty", "packetizer", "packet_rtl_legal",
    "packet_rows_checked", "packet_violating_rows", "packet_rule_counts", "packet_legality",
    "bytes_loaded", "bytes_written", "bytes_loaded_sp0", "bytes_loaded_sp1", "bytes_stored_sp0",
    "bytes_stored_sp1", "bytes_total", "flops", "arithmetic_intensity", "emulated_layer_count",
    "elapsed_s_run_graph", "elapsed_s_wall", "host_compile_s", "host_sim_s", "host_compile_cpu_s",
    "host_sim_cpu_s", "cycles", "stalls", "coverage_emulated", "coverage_numpy",
    "coverage_passthrough", "coverage_total_nodes", "coverage_source", "backend_values_seen",
] + [f"dyn_retired_{c}" for c in RETIRED_CLASSES] + [
    "flops_matmul", "flops_vector", "flops_scalar", "flops_per_dyn_packet", "layers", "provenance",
    "notes",
]

# The eleven keys added in 1.4, written after "provenance" and before "notes".
V14_KEYS = [
    "path", "target", "run_group", "leg_status", "leg_status_reason", "opt_level", "program",
    "tools", "target_metrics", "output_check", "cross_checks",
]

PATHS = ("fx", "elf", "mlir")
TARGETS = ("fsim", "cycle", "rtl")
LEGACY_TARGET = "fsim+cycle"      # only from a stand-alone two-backend ELF run
LEG_STATUSES = ("ran", "failed")
VERDICTS = ("pass", "fail", "not_checked")
PROGRAM_KINDS = ("fx-node-images", "elf")

GIT_KEYS = ("sha", "short_sha", "branch", "dirty")
TOOL_KEYS = ("harness", "path_driver", "compiler", "kernels", "simulator", "rtl")
OUTPUT_CHECK_KEYS = ("verdict", "reference", "method", "source", "atol", "rtol", "nodes_total",
                     "nodes_passed", "failing_nodes", "final_cosine", "reason")
FSIM_METRIC_KEYS = ("dyn_packets", "dyn_packets_non_nop", "retired_instructions", "bytes_loaded",
                    "bytes_written", "bytes_total", "flops", "programs_run", "scope")
CYCLE_METRIC_KEYS = ("cycles", "stalls", "cycle_breakdown", "cycles_by_function", "per_program",
                     "programs_run", "programs_failed", "nodes_not_simulated", "limit", "scope")
RTL_METRIC_KEYS = ("cycles", "timed_out", "timeout_cycles", "verilator_wall_s", "docker_wall_s",
                   "axi_summary", "axi_by_master", "dump_bytes", "scope")
METRIC_KEYS = {"fsim": FSIM_METRIC_KEYS, "cycle": CYCLE_METRIC_KEYS, "rtl": RTL_METRIC_KEYS}

SCOPE_ELF = "one linked ELF, whole model"


def scope_per_node(n) -> str:
    return (f"sum over {n} per-node programs, each from a cold start, "
            "host hand-off between nodes")


def infer_leg(summary: dict) -> tuple[str, str, bool]:
    """``(path, target, inferred)`` of a run summary.

    Schema 1.4 records both. An older summary does not: they are inferred from its
    writer, and ``inferred`` is True so a reader can mark the label. The ELF ingest
    (``bench/inference``) is the only writer of ``inference_stack``, and one stand-alone
    run of it covers both simulators (``fsim+cycle``) when it has packets and cycles;
    everything else older than 1.4 came from ``bench/run_benchmark.py``: FX on the
    functional simulator. This is the one place that rule lives (``list``, ``compare``
    and the workbench use it)."""
    version = str(summary.get("schema_version") or "").split(".")
    try:
        v14 = (int(version[0]), int(version[1])) >= (1, 4)
    except (ValueError, IndexError):
        v14 = False
    if v14 and summary.get("path"):
        return summary["path"], summary.get("target"), False
    if "inference_stack" not in summary:
        return "fx", "fsim", True
    has_cycles, has_packets = summary.get("cycles") is not None, summary.get("dyn_packets") is not None
    return "elf", LEGACY_TARGET if has_cycles and has_packets else "cycle" if has_cycles else "fsim", True


def git_block(info: dict | None, **extra) -> dict | None:
    """``{sha, short_sha, branch, dirty}`` plus ``extra``; never a filesystem path."""
    if not info or not info.get("sha"):
        if not extra:
            return None
        info = info or {}
    out = {k: info.get(k) for k in GIT_KEYS}
    if out["short_sha"] is None and out["sha"]:
        out["short_sha"] = out["sha"][:7]
    out.update(extra)
    return out


def tools_block(harness=None, path_driver=None, compiler=None, kernels=None, simulator=None,
                rtl=None) -> dict:
    return {"harness": harness, "path_driver": path_driver, "compiler": compiler,
            "kernels": kernels, "simulator": simulator, "rtl": rtl}


def target_metrics(target: str, **values) -> dict:
    """``{target: {...}}`` with every documented key present (None when unknown)."""
    keys = METRIC_KEYS[target]
    unknown = set(values) - set(keys)
    if unknown:
        raise KeyError(f"not {target} metrics: {sorted(unknown)}")
    return {target: {k: values.get(k) for k in keys}}


def output_check(verdict: str, *, source: str, reference=None, method=None, atol=None, rtol=None,
                 nodes_total=None, nodes_passed=None, failing_nodes=None, final_cosine=None,
                 reason=None) -> dict:
    if verdict == "not_checked" and not reason:
        raise ValueError("output_check: a reason is mandatory when not_checked")
    return {"verdict": verdict, "reference": reference, "method": method, "source": source,
            "atol": atol, "rtol": rtol, "nodes_total": nodes_total, "nodes_passed": nodes_passed,
            "failing_nodes": list(failing_nodes or []), "final_cosine": final_cosine,
            "reason": reason}


def program_block(kind: str, builder: str, *, linked: bool, count: int, sha256=None,
                  nbytes=None) -> dict:
    return {"kind": kind, "builder": builder, "linked": linked, "count": count,
            "sha256": sha256, "bytes": nbytes}


def blank_summary() -> dict:
    """Every 1.3 key = None (``layers`` = []), plus the 1.4 keys, in file order."""
    s = {k: None for k in V13_KEYS if k != "notes"}
    s["schema_version"] = SCHEMA_VERSION
    s["layers"] = []
    s["provenance"] = {}
    for k in V14_KEYS:
        s[k] = None
    s["notes"] = []
    return s


def stamp(summary: dict, **fields) -> dict:
    """Set 1.4 keys on ``summary`` keeping them between ``provenance`` and ``notes``."""
    unknown = set(fields) - set(V14_KEYS)
    if unknown:
        raise KeyError(f"not schema-1.4 keys: {sorted(unknown)}")
    notes = summary.pop("notes", [])
    old = {k: summary.pop(k, None) for k in V14_KEYS}
    old.update(fields)
    summary["schema_version"] = SCHEMA_VERSION
    summary.update(old)
    summary["notes"] = notes if notes is not None else []
    return summary


def _is_abs_path(v) -> bool:
    return isinstance(v, str) and (v.startswith("/") or v.startswith("~/") or v == "~")


def _walk(obj, where: str):
    """(dotted location, leaf value) of every leaf under ``obj``."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, f"{where}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _walk(v, f"{where}[{i}]")
    else:
        yield where, obj


def validate(summary: dict) -> list[str]:
    """Problems with the 1.4 part of a summary (empty list = valid)."""
    p: list[str] = []
    if not isinstance(summary, dict):
        return ["summary is not an object"]
    if summary.get("schema_version") != SCHEMA_VERSION:
        p.append(f"schema_version is {summary.get('schema_version')!r}, expected {SCHEMA_VERSION!r}")
    for k in V13_KEYS + V14_KEYS:
        if k not in summary:
            p.append(f"missing key {k}")
    if p:
        return p
    path, target = summary["path"], summary["target"]
    if path not in PATHS:
        p.append(f"path {path!r} not in {PATHS}")
    legacy = target == LEGACY_TARGET and path == "elf" and summary["run_group"] is None
    if target not in TARGETS and not legacy:
        p.append(f"target {target!r} not in {TARGETS}")
    if summary["leg_status"] not in LEG_STATUSES:
        p.append(f"leg_status {summary['leg_status']!r} not in {LEG_STATUSES}")
    if summary["leg_status"] == "failed" and not summary["leg_status_reason"]:
        p.append("leg_status failed without leg_status_reason")
    if summary["run_group"] is not None and not isinstance(summary["run_group"], str):
        p.append("run_group must be a string or null")
    if summary["opt_level"] is not None and not isinstance(summary["opt_level"], str):
        p.append("opt_level must be a string or null")
    prog = summary["program"]
    if not isinstance(prog, dict) or set(prog) != {"kind", "builder", "linked", "count", "sha256", "bytes"}:
        p.append("program must have exactly kind, builder, linked, count, sha256, bytes")
    elif prog["kind"] not in PROGRAM_KINDS:
        p.append(f"program.kind {prog['kind']!r} not in {PROGRAM_KINDS}")
    tools = summary["tools"]
    if not isinstance(tools, dict) or set(tools) != set(TOOL_KEYS):
        p.append(f"tools must have exactly {TOOL_KEYS}")
    else:
        for name, block in tools.items():
            if block is None:
                continue
            if not isinstance(block, dict):
                p.append(f"tools.{name} must be an object or null")
                continue
            for v in block.values():
                if _is_abs_path(v):
                    p.append(f"tools.{name} carries a filesystem path: {v!r}")
    for where, v in _walk(summary.get("provenance") or {}, "provenance"):
        if _is_abs_path(v):
            p.append(f"{where} carries a filesystem path: {v!r}")
    tm = summary["target_metrics"]
    want = {"fsim", "cycle"} if legacy else {target}
    if not isinstance(tm, dict) or set(tm) != want:
        p.append(f"target_metrics must have exactly the key(s) {sorted(want)}")
    else:
        for t, block in tm.items():
            if t in METRIC_KEYS and (not isinstance(block, dict) or set(block) != set(METRIC_KEYS[t])):
                p.append(f"target_metrics.{t} must have exactly {METRIC_KEYS[t]}")
    oc = summary["output_check"]
    if not isinstance(oc, dict) or set(oc) != set(OUTPUT_CHECK_KEYS):
        p.append(f"output_check must have exactly {OUTPUT_CHECK_KEYS}")
    else:
        if oc["verdict"] not in VERDICTS:
            p.append(f"output_check.verdict {oc['verdict']!r} not in {VERDICTS}")
        if oc["verdict"] == "not_checked" and not oc["reason"]:
            p.append("output_check.reason is mandatory when not_checked")
    cc = summary["cross_checks"]
    if summary["run_group"] is None:
        if cc is not None:
            p.append("cross_checks must be null for a stand-alone run")
    elif not isinstance(cc, list):
        p.append("cross_checks must be a list inside a group")
    if target == "rtl" and summary.get("cycles") is not None:
        p.append("an RTL leg must have top-level cycles null (RTL cycles live in target_metrics.rtl)")
    return p
