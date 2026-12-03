"""Ingest atalla-inference / atalla-sim artifacts into the harness summary schema.

Pure standard library: no torch, numpy, compiler or simulator is needed to
*read* a run, so this module (and its test) work on any machine.

Input is a ``raw/`` directory as written by ``sb_stack_runner.py``:

    upstream files, copied byte-for-byte
        kernel_manifest.json      atalla-inference build_model.py / verify_model.py
        tensor_manifest.json      atalla-inference run_schedule
        numerical_report.json     atalla-inference verify_model.py (cycle-accurate)
        inference.<backend>.json  atalla-inference inference.py (checkpoint runs)
        functional_perf.out       atalla-functional-sim PerfMetrics dump
    simulator reports, serialised by the runner without modification
        atalla_sim_perf.json      atalla-sim PerfMonitor.report()
        atalla_sim_profile.json   atalla-sim Profiler.report(), rolled up by function
    Software Benchmarking measurements (prefix sb_)
        sb_layer_attribution.json per-layer cycles / packets (observer, see runner)
        sb_functional_report.json per-layer accuracy on the functional sim
        sb_cycle_report.json      per-layer accuracy on atalla-sim (same code path)
        sb_schedule_calls.json    kernel calls parsed from graph_schedule.c
        sb_runner_meta.json       versions, timings, simulator configuration

Output is the dict that ``bench/run_benchmark.py`` calls ``summary.json``:
every key that harness writes is present (``null`` when the inference stack
has no equivalent), ``cycles`` / ``stalls`` are filled from atalla-sim, and
everything that has no legacy column lives under ``inference_stack``.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

SCHEMA_VERSION = 1
HARNESS_SCHEMA_VERSION = "1.4"  # bench/run_benchmark.py SUMMARY_SCHEMA_VERSION

# Same list as bench/run_benchmark.py RETIRED_CLASSES (functional-sim buckets).
RETIRED_CLASSES = [
    "branch_control", "sdma", "scalar_mem", "scalar_alu",
    "vector_mem", "vector_alu", "gemm_systolic", "move_convert",
]

# Every top-level key bench/run_benchmark.py summarize() writes. The test
# asserts the ingested summary has all of them.
HARNESS_SUMMARY_KEYS = [
    "run_id", "model", "model_class", "tag", "scale", "seed", "seed_requested",
    "validate_inputs", "flags", "timestamp_utc", "strict_pass",
    "strict_enforced", "verdict", "schema_version",
    "strict_fail_reasons", "run_returncode", "final_cosine", "rel_l2", "rel_max",
    "max_abs_error", "sched_packets", "sched_slots_filled", "dyn_packets",
    "retired_instructions", "static_fill", "dynamic_fill", "sched_slot_histogram",
    "bytes_loaded", "bytes_written", "bytes_loaded_sp0", "bytes_loaded_sp1",
    "bytes_stored_sp0", "bytes_stored_sp1", "bytes_total", "flops",
    "arithmetic_intensity", "emulated_layer_count", "elapsed_s_run_graph",
    "elapsed_s_wall", "cycles", "stalls", "coverage_emulated", "coverage_numpy",
    "coverage_passthrough", "coverage_total_nodes", "coverage_source",
    "backend_values_seen", "flops_matmul", "flops_vector", "flops_scalar",
    "flops_per_dyn_packet", "layers", "provenance", "notes",
    # schema 1.2: packetizer and packet legality
    "sched_packets_empty", "dyn_packets_non_nop", "packetizer", "packet_rtl_legal",
    "packet_rows_checked", "packet_violating_rows", "packet_rule_counts", "packet_legality",
    # schema 1.3 (the size fields of close/size-push): not measured on the ELF path, always null
    "model_size", "host_compile_s", "host_sim_s", "host_compile_cpu_s", "host_sim_cpu_s",
    # schema 1.4: unified harness (bench/harness/schema.py)
    "path", "target", "run_group", "leg_status", "leg_status_reason", "opt_level", "program",
    "tools", "target_metrics", "output_check", "cross_checks",
] + [f"dyn_retired_{c}" for c in RETIRED_CLASSES]

HARNESS_LAYER_KEYS = [
    "node", "op", "backend", "shape", "elems", "cos_sim", "rel_l2", "rel_max",
    "max_abs_error", "sched_packets", "dyn_packets", "retired_instructions",
    "static_fill", "bytes_loaded", "bytes_written", "bytes_loaded_sp0",
    "bytes_loaded_sp1", "bytes_stored_sp0", "bytes_stored_sp1", "flops",
    "flops_matmul", "flops_vector", "flops_scalar", "arithmetic_intensity",
    "map_kind", "dyn_packets_non_nop", "packet_violating_rows",
] + [f"dyn_retired_{c}" for c in RETIRED_CLASSES]

# atalla-sim PerfMonitor instruction classes -> the unit that executes them.
MIX_GROUPS = {
    "scalar": ["scalar_alu", "scalar_bf16", "scalar_muldiv", "convert", "scalar_other"],
    "scalar_mem": ["scalar_load", "scalar_store"],
    "branch": ["branch", "halt"],
    "vector": ["vector_lane", "vector_reduce", "move", "transpose", "vector_other"],
    "vector_mem": ["vreg_load", "vreg_store"],
    "systolic": ["gemm", "weight_load"],
    "sdma": ["sdma_load", "sdma_store"],
}

_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*_kernel)\s*\((.*?)\)\s*!=\s*0")
_TENSOR_RE = re.compile(r"&tensor_([A-Za-z0-9_]+)_ref")


# --------------------------------------------------------------------------- #
# small parsers
# --------------------------------------------------------------------------- #
def parse_schedule_calls(schedule_c: str) -> list[dict]:
    """Kernel calls of ``run_graph`` in execution order.

    atalla-inference emits ``if (X_kernel(<args>) != 0) return -1;`` once per
    scheduled node. Returns ``[{"index", "abi_symbol", "tensors"}]``.
    """
    body = schedule_c.split("int run_graph(void)", 1)
    text = body[1] if len(body) == 2 else schedule_c
    calls = []
    for m in _CALL_RE.finditer(text):
        calls.append({"index": len(calls), "abi_symbol": m.group(1),
                      "tensors": _TENSOR_RE.findall(m.group(2))})
    return calls


def match_calls_to_bindings(calls: list[dict], bindings: list[dict]) -> list[dict | None]:
    """For each call, the kernel_manifest binding it executes.

    Bindings are in graph order and a superset of the calls (a node folded
    into its consumer, e.g. ``mul`` folded into ``add`` as a scale argument,
    has a binding but no call). A call matches the next unused binding with
    the same ABI symbol whose node name is one of the call's tensors.
    """
    out, start = [], 0
    for call in calls:
        hit = None
        for i in range(start, len(bindings)):
            b = bindings[i]
            if b.get("abi_symbol") == call["abi_symbol"] and b.get("node") in call["tensors"]:
                hit = i
                break
        if hit is None:
            out.append(None)
        else:
            out.append(bindings[hit])
            start = hit + 1
    return out


def parse_perf_out(text: str) -> dict:
    """atalla-functional-sim ``*_perf.out``: ``key: number`` per line."""
    out = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        v = v.strip()
        try:
            f = float(v)
        except ValueError:
            continue
        out[k.strip()] = int(f) if f.is_integer() else f
    return out


def _load(raw: Path, name: str):
    p = raw / name
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def _div(a, b):
    if a is None or b in (None, 0):
        return None
    return a / b


def _prod(shape):
    n = 1
    for s in shape or []:
        n *= int(s)
    return n


def group_mix(mix: dict) -> dict:
    """atalla-sim instruction mix rolled up by executing unit (counts)."""
    known = {c for cs in MIX_GROUPS.values() for c in cs}
    out = {g: sum(int(mix.get(c, 0)) for c in cs) for g, cs in MIX_GROUPS.items()}
    out["other"] = sum(int(v) for k, v in mix.items() if k not in known)
    return out


def cycle_shares(breakdown: dict, cycles: int) -> dict:
    """PerfMonitor.cycle_breakdown as a few named shares that sum to 1."""
    b = {k: int(v) for k, v in (breakdown or {}).items()}
    tot = cycles or sum(b.values()) or 1
    stall_hazard = sum(v for k, v in b.items() if k.startswith("stall:hazard"))
    stall_all = sum(v for k, v in b.items() if k.startswith("stall"))
    hazard_by = {}
    for k, v in b.items():
        if k.startswith("stall:hazard:"):
            hazard_by[k.split(":", 2)[2]] = v / tot
    return {
        "issue": b.get("issue", 0) / tot,
        "frontend_icache_miss": b.get("frontend:icache", 0) / tot,
        "frontend_refill_after_flush": b.get("frontend:refill", 0) / tot,
        "stall_register_hazard": stall_hazard / tot,
        "stall_other": (stall_all - stall_hazard) / tot,
        "halt_drain": sum(v for k, v in b.items() if k.startswith("halt")) / tot,
        "stall_hazard_waiting_on": dict(sorted(hazard_by.items(), key=lambda kv: -kv[1])),
    }


def unit_utilisation(unit_busy: dict, cycles: int) -> dict:
    """Busy-cycle fraction per hardware unit, plus the headline groups.

    A unit is "busy" in a cycle when atalla-sim's PerfMonitor sees work in it;
    several units can be busy in the same cycle, so these do NOT sum to 1.
    """
    tot = cycles or 1

    def frac(name):
        v = (unit_busy or {}).get(name)
        if v is None:
            return 0.0
        return (v["cycles"] if isinstance(v, dict) else v) / tot

    names = sorted(unit_busy or {})
    return {
        "systolic_array": frac("array"),
        "gsau": frac("gsau"),
        "vector_lanes": frac("lanes"),
        "vector_load_store": {n: frac(n) for n in names if n.startswith("vlsu")},
        "transpose": frac("transpose"),
        "scalar_execute": {n: frac(n) for n in names if n.startswith("ex")},
        "scalar_lsu": frac("lsu"),
        "dcache": frac("dcache"),
        "sdma": {n: frac(n) for n in names if n.startswith("sdma")},
        "sdma_any_upper_bound": min(1.0, sum(frac(n) for n in names if n.startswith("sdma"))),
        "dram_channel": frac("dram_channel"),
    }


# --------------------------------------------------------------------------- #
# the ingest
# --------------------------------------------------------------------------- #
def _acc_by_node(report: dict | None) -> dict:
    return {r["node"]: r for r in (report or {}).get("results", [])}


def _layer_rows(raw: Path, manifest: dict, notes: list[str]) -> tuple[list[dict], dict]:
    calls = _load(raw, "sb_schedule_calls.json") or []
    bindings = manifest.get("bindings", [])
    matched = match_calls_to_bindings(calls, bindings)
    if any(m is None for m in matched):
        notes.append("some graph_schedule.c calls did not match a kernel_manifest binding; "
                     "those rows carry the ABI symbol only")
    attr = _load(raw, "sb_layer_attribution.json") or {}
    ca = attr.get("cycle_accurate") or {}
    fn = attr.get("functional") or {}
    ca_layers = ca.get("layers") or []
    fn_layers = fn.get("layers") or []
    ca_ok = bool(ca.get("valid")) and len(ca_layers) == len(calls)
    fn_ok = bool(fn.get("valid")) and len(fn_layers) == len(calls)
    if ca and not ca_ok:
        notes.append("cycle-accurate per-layer attribution rejected: " + str(ca.get("reason")))
    if fn and not fn_ok:
        notes.append("functional per-layer attribution rejected: " + str(fn.get("reason")))

    upstream = _load(raw, "numerical_report.json")
    acc_up = _acc_by_node(upstream)
    acc_ca = _acc_by_node(_load(raw, "sb_cycle_report.json"))
    acc_fn = _acc_by_node(_load(raw, "sb_functional_report.json"))
    perf = _load(raw, "atalla_sim_perf.json") or {}
    total_cycles = perf.get("cycles")

    rows = []
    for i, call in enumerate(calls):
        b = matched[i] or {}
        node = b.get("node")
        up, a_ca, a_fn = acc_up.get(node), acc_ca.get(node), acc_fn.get(node)
        # headline accuracy: atalla-inference's own report when it has the node,
        # else the SB comparison (cycle-accurate first, then functional).
        main = up or a_ca or a_fn or {}
        src = ("atalla-inference numerical_report.json (cycle-accurate)" if up else
               "sb_cycle_report.json" if a_ca else
               "sb_functional_report.json" if a_fn else None)
        ext = a_ca or a_fn or {}
        f = (fn_layers[i].get("perf_delta") or {}) if fn_ok else {}
        c = ca_layers[i] if ca_ok else {}
        flops = f.get("flops_total")
        moved = (f.get("bytes_loaded") or 0) + (f.get("bytes_stored") or 0) if f else None
        row = {
            "node": node,
            "op": b.get("operation"),
            "backend": "atalla-inference-elf",
            "shape": b.get("output_shape"),
            "elems": _prod(b.get("output_shape")) if b.get("output_shape") else None,
            "cos_sim": main.get("cosine_similarity"),
            "rel_l2": ext.get("rel_l2"),
            "rel_max": ext.get("rel_max"),
            "max_abs_error": main.get("max_abs"),
            "sched_packets": None,
            "dyn_packets": f.get("packets_executed"),
            # PerfMetrics sets instructions_executed once at the end of a run; the
            # counter that advances per instruction is assembly_instructions_executed
            "retired_instructions": f.get("assembly_instructions_executed"),
            "static_fill": None,
            "bytes_loaded": f.get("bytes_loaded"),
            "bytes_written": f.get("bytes_stored"),
            "bytes_loaded_sp0": f.get("bytes_loaded_sp0"),
            "bytes_loaded_sp1": f.get("bytes_loaded_sp1"),
            "bytes_stored_sp0": f.get("bytes_stored_sp0"),
            "bytes_stored_sp1": f.get("bytes_stored_sp1"),
            "flops": flops,
            "flops_matmul": f.get("flops_matmul"),
            "flops_vector": f.get("flops_vector"),
            "flops_scalar": f.get("flops_scalar"),
            "arithmetic_intensity": _div(flops, moved),
            "map_kind": None,
            "packet_violating_rows": None,   # ELF image: not audited statically
        }
        for cls in RETIRED_CLASSES:
            row[f"dyn_retired_{cls}"] = f.get(f"dyn_retired_{cls}")
        # ---- extensions (no legacy column) ----
        cyc = c.get("cycles")
        row.update({
            "call_index": i,
            "abi_symbol": call["abi_symbol"],
            "library_source": b.get("library_source"),
            "input_shapes": b.get("input_shapes"),
            "accuracy_source": src,
            "passed": main.get("passed"),
            "mean_abs_error": main.get("mean_abs"),
            "accuracy_cycle_accurate": a_ca,
            "accuracy_functional": a_fn,
            "bit_exact_functional_vs_cycle": (a_fn or {}).get("bit_exact_vs_cycle_accurate"),
            "cycles": cyc,
            "cycle_share": _div(cyc, total_cycles),
            "cycle_breakdown": c.get("buckets"),
            "cycle_shares": cycle_shares(c.get("buckets"), cyc) if cyc else None,
            "cycles_by_function": c.get("functions"),
            "unit_busy_cycles": c.get("busy"),
            "unit_utilisation": unit_utilisation(c.get("busy"), cyc) if cyc else None,
            "ca_packets_issued": c.get("packets"),
            "ca_ops_issued": sum((c.get("mix") or {}).values()) if c.get("mix") is not None else None,
            "instruction_mix": c.get("mix"),
            "instruction_mix_by_unit": group_mix(c.get("mix")) if c.get("mix") is not None else None,
            "icache_fills": c.get("icache_fills"),
            "dram_bytes": c.get("dram_bytes"),
            "array_mac_ops": c.get("mac_ops"),
            "dyn_packets_non_nop": f.get("packets_executed_non_nop"),
            "functional_packets_by_function": (fn_layers[i].get("functions") if fn_ok else None),
        })
        rows.append(row)

    other = {
        "cycle_accurate_valid": ca_ok,
        "functional_valid": fn_ok,
        "cycle_accurate_non_layer": {k: ca.get(k) for k in ("glue", "halt_drain") if ca.get(k)},
        "functional_non_layer": {k: fn.get(k) for k in ("glue",) if fn.get(k)},
        "method": attr.get("method"),
    }
    return rows, other


BACKEND_TARGET = {"functional": "fsim", "cycle-accurate": "cycle"}


def leg_targets(raw: Path, meta: dict) -> list[str]:
    """Which simulators this raw directory is a run of: ``["fsim"]``, ``["cycle"]`` or both.

    The runner records the requested backends in ``sb_runner_meta.json``; a raw
    directory without that file is classified by the reports it contains, and an
    empty one counts as the legacy two-backend run (the wrapper's default).
    """
    asked = [BACKEND_TARGET[b] for b in (meta.get("backends") or []) if b in BACKEND_TARGET]
    if not asked and not meta.get("backends"):
        if (raw / "functional_perf.out").is_file() or (raw / "sb_functional_report.json").is_file():
            asked.append("fsim")
        if (raw / "atalla_sim_perf.json").is_file() or (raw / "sb_cycle_report.json").is_file():
            asked.append("cycle")
    return [t for t in ("fsim", "cycle") if t in asked] or ["fsim", "cycle"]


def _tool(repos: dict, repo: str, **extra):
    r = repos.get(repo) or {}
    if not r.get("sha") and not extra:
        return None
    return {"sha": r.get("sha"), "short_sha": r.get("short_sha"), "branch": r.get("branch"),
            "dirty": r.get("dirty"), **extra}


def _v14_fields(s: dict, targets: list[str], meta: dict, repos: dict, reports: dict,
                perf: dict | None, profile: dict | None) -> dict:
    """Schema-1.4 keys of an ELF leg (see bench/harness/schema.py for the layout)."""
    missing = []
    if "fsim" in targets and s["dyn_packets"] is None:
        missing.append("the functional simulator produced no functional_perf.out")
    if "cycle" in targets and s["cycles"] is None:
        missing.append("atalla-sim produced no cycle count")
    errors = [str(e).strip().splitlines()[-1] for e in (meta.get("errors") or []) if str(e).strip()]
    reason = "; ".join(missing + errors[:2]) or None

    used = [reports[k] for k in (("sb_functional",) if targets == ["fsim"] else
                                 ("sb_cycle", "upstream") if targets == ["cycle"] else
                                 ("sb_cycle", "upstream", "sb_functional")) if reports.get(k) is not None]
    compared = sum(len(rep.get("results") or []) for rep in used)
    if used and compared == 0:
        # a report with no row compared nothing: all([]) is True, but that is not a pass
        check = {"verdict": "not_checked", "reference": None, "method": None,
                 "source": "bench/inference/sb_stack_runner.py compare_layers", "atol": None, "rtol": None,
                 "nodes_total": 0, "nodes_passed": 0, "failing_nodes": [], "final_cosine": None,
                 "reason": "the accuracy report compared no node"}
    elif used:
        main = used[0]
        res = main.get("results") or []
        failing = sorted({r["node"] for rep in used for r in (rep.get("results") or []) if not r.get("passed")})
        ok = all(bool(rep.get("passed")) and bool(rep.get("results")) for rep in used)
        check = {"verdict": "pass" if ok else "fail",
                 "reference": "PyTorch bfloat16 activations of the traced graph (torch.fx Interpreter)",
                 "method": "per node, |actual - expected| <= atol + rtol * |expected| (numpy.allclose)",
                 "source": "bench/inference/sb_stack_runner.py compare_layers"
                           + (" and atalla-inference numerical_report.json" if reports.get("upstream") is not None
                              and "cycle" in targets else ""),
                 "atol": main.get("atol"), "rtol": main.get("rtol"),
                 "nodes_total": len(res), "nodes_passed": sum(1 for r in res if r.get("passed")),
                 "failing_nodes": failing, "final_cosine": s.get("final_cosine"),
                 "reason": None if ok else ("outside tolerance: " + ", ".join(failing)) if failing
                 else "a report used for the verdict compared no node"}
    else:
        check = {"verdict": "not_checked", "reference": None, "method": None,
                 "source": "bench/inference/sb_stack_runner.py compare_layers", "atol": None, "rtol": None,
                 "nodes_total": None, "nodes_passed": None, "failing_nodes": [], "final_cosine": None,
                 "reason": "no per-layer accuracy report in raw/ (the simulator did not finish, or the "
                           "comparison itself failed)"}

    sim_cfg = meta.get("atalla_sim_config") or {}
    cycle_cfg = None
    if sim_cfg:
        ic = sim_cfg.get("icache") or {}
        cycle_cfg = "atalla-sim %s, default machine config of verify_model.py: icache %s bytes %s, DRAM %s" % (
            sim_cfg.get("atalla_sim_version"), ic.get("size_bytes"), ic.get("starts"), sim_cfg.get("dram_model"))
    fsim_tool = _tool(repos, "functional_sim", name="atalla-functional-sim",
                      config="atalla-inference functional_fourpad (four scratchpads)")
    cycle_tool = _tool(repos, "atalla_sim", name="atalla-sim", config=cycle_cfg)
    if targets == ["fsim"]:
        simulator = fsim_tool
    elif targets == ["cycle"]:
        simulator = cycle_tool
    else:
        simulator = _tool(repos, "atalla_sim", name="atalla-sim (cycle) + atalla-functional-sim %s (functional)"
                          % ((repos.get("functional_sim") or {}).get("short_sha")), config=cycle_cfg)
    opt = meta.get("compiler_opt_level")
    scope = "one linked ELF, whole model"
    tm = {}
    if "fsim" in targets:
        tm["fsim"] = {"dyn_packets": s["dyn_packets"], "dyn_packets_non_nop": s["dyn_packets_non_nop"],
                      "retired_instructions": s["retired_instructions"], "bytes_loaded": s["bytes_loaded"],
                      "bytes_written": s["bytes_written"], "bytes_total": s["bytes_total"], "flops": s["flops"],
                      "programs_run": 1 if s["dyn_packets"] is not None else 0, "scope": scope}
    if "cycle" in targets:
        by_fn = {f["function"]: f["cycles"] for f in (profile or {}).get("by_function") or []} or None
        tm["cycle"] = {"cycles": s["cycles"], "stalls": s["stalls"],
                       "cycle_breakdown": (perf or {}).get("cycle_breakdown"), "cycles_by_function": by_fn,
                       "per_program": None, "programs_run": 1 if s["cycles"] is not None else 0,
                       "programs_failed": 0 if s["cycles"] is not None else 1, "nodes_not_simulated": 0,
                       "limit": meta.get("limit"), "scope": scope}
    return {
        "path": "elf",
        "target": "+".join(targets),
        "run_group": None,
        "leg_status": "failed" if missing else "ran",
        # runner errors (a comparison or a tensor dump that raised) are kept even when the simulator
        # produced its count: the harness fails a leg whose driver exited non-zero without a fail verdict
        "leg_status_reason": reason if (missing or errors) else None,
        "opt_level": None if opt is None else f"O{opt}",
        "program": {"kind": "elf", "builder": "atalla-inference build_model.py", "linked": True, "count": 1,
                    "sha256": s["provenance"].get("elf_sha256"), "bytes": s["provenance"].get("elf_bytes")},
        "tools": {
            "harness": _tool(repos, "atalla_models"),
            "path_driver": _tool(repos, "atalla_inference", name="atalla-inference build_model.py"),
            "compiler": _tool(repos, "compiler", name="aihw-ppci-compiler",
                              invocation=meta.get("compiler_policy")),
            "kernels": _tool(repos, "atalla_kernels", name="atalla-kernels"),
            "simulator": simulator,
            "rtl": None,
        },
        "target_metrics": tm,
        "output_check": check,
        "cross_checks": None,
    }


def _relative_to_inference(path, repos: dict):
    """A path as it may be committed: relative to the atalla-inference checkout when it is
    inside it (``.`` for the checkout itself), else its directory or file name only. Never
    absolute (schema 1.4: no filesystem paths in ``tools`` or ``provenance``)."""
    if not path:
        return None
    p = Path(str(path))
    if not p.is_absolute():
        return str(p)
    root = (repos.get("atalla_inference") or {}).get("path")
    if root:
        try:
            return str(p.relative_to(root))
        except ValueError:
            pass
    return p.name


def portable_repos(repos: dict) -> dict:
    """``config.repos`` with each ``path`` made portable (see :func:`_relative_to_inference`)."""
    out = {}
    for name, info in (repos or {}).items():
        info = dict(info or {})
        if info.get("path"):
            info["path"] = _relative_to_inference(info["path"], repos)
        out[name] = info
    return out


def summarize(raw_dir, config: dict | None = None) -> dict:
    """Build the harness-schema summary dict from a raw artifact directory.

    A raw directory may hold one backend only (a leg of ``bench/atalla_bench.py``):
    the fields the other simulator would have measured are then null. Nothing is
    copied between sibling legs.
    """
    raw = Path(raw_dir)
    config = config or {}
    notes: list[str] = list(config.get("notes") or [])
    manifest = _load(raw, "kernel_manifest.json") or {}
    meta = _load(raw, "sb_runner_meta.json") or {}
    upstream = _load(raw, "numerical_report.json")
    rep_ca = _load(raw, "sb_cycle_report.json")
    rep_fn = _load(raw, "sb_functional_report.json")
    perf = _load(raw, "atalla_sim_perf.json")
    profile = _load(raw, "atalla_sim_profile.json")
    fperf_path = raw / "functional_perf.out"
    fperf = parse_perf_out(fperf_path.read_text()) if fperf_path.is_file() else {}
    inf = {}
    for p in sorted(raw.glob("inference.*.json")):
        inf[p.name[len("inference."):-len(".json")]] = json.loads(p.read_text())

    targets = leg_targets(raw, meta)
    if "cycle" not in targets:
        upstream = None            # numerical_report.json is atalla-sim's; not this leg's

    layers, attr_meta = _layer_rows(raw, manifest, notes)
    final = layers[-1] if layers else {}

    passes = {}
    if upstream is not None:
        passes["atalla_inference_numerical_report"] = bool(upstream.get("passed"))
    if rep_ca is not None:
        passes["sb_cycle_accurate"] = bool(rep_ca.get("passed"))
    if rep_fn is not None:
        passes["sb_functional"] = bool(rep_fn.get("passed"))
    strict_pass = all(passes.values()) if passes else None
    fail_reasons = [k for k, v in passes.items() if not v]
    for rep, label in ((upstream, "numerical_report"), (rep_ca, "sb_cycle_report"),
                       (rep_fn, "sb_functional_report")):
        for r in (rep or {}).get("results", []):
            if not r.get("passed"):
                fail_reasons.append(f"{label}:{r['node']} max_abs={r.get('max_abs')}")

    cycles = (perf or {}).get("cycles")
    if cycles is None and upstream:
        cycles = upstream.get("cycles")
    breakdown = (perf or {}).get("cycle_breakdown") or {}
    stalls = sum(v for k, v in breakdown.items() if k.startswith("stall")) if perf else None
    dyn_pk = fperf.get("packets_executed")
    retired = fperf.get("instructions_executed")
    flops = fperf.get("flops_total")
    loaded, stored = fperf.get("bytes_loaded"), fperf.get("bytes_stored")
    n_bind = len(manifest.get("bindings", []))

    s = {
        "run_id": config.get("run_id"),
        "model": config.get("model"),
        "model_class": config.get("model_class"),
        "tag": config.get("tag"),
        "scale": config.get("scale"),
        "seed": config.get("seed"),
        "seed_requested": config.get("seed"),
        # one linked ELF: every layer consumes the simulated output of the layer before
        "validate_inputs": "chained (single linked ELF)",
        "flags": config.get("flags", ""),
        "timestamp_utc": config.get("timestamp_utc"),
        "strict_pass": strict_pass,
        # schema 1.1: the ELF path records the strict verdict but never gates on it
        "strict_enforced": False,
        "schema_version": HARNESS_SCHEMA_VERSION,
        "verdict": None if strict_pass is None else ("pass" if strict_pass else "fail"),
        "strict_fail_reasons": fail_reasons,
        "run_returncode": config.get("returncode"),
        # accuracy of the last scheduled node
        "final_cosine": final.get("cos_sim"),
        "rel_l2": final.get("rel_l2"),
        "rel_max": final.get("rel_max"),
        "max_abs_error": final.get("max_abs_error"),
        # packet work: functional sim, whole ELF
        "sched_packets": fperf.get("packets_static_total"),
        "sched_slots_filled": fperf.get("packet_slots_filled"),
        "dyn_packets": dyn_pk,
        "retired_instructions": retired,
        "static_fill": _div(fperf.get("packet_slots_filled"), fperf.get("packet_slots_total")),
        "dynamic_fill": _div(fperf.get("packet_slots_executed_filled"),
                             fperf.get("packet_slots_executed")),
        "sched_slot_histogram": None,
        "sched_packets_empty": (fperf["packets_static_total"] - fperf["packets_static_non_nop"])
        if fperf.get("packets_static_total") is not None and fperf.get("packets_static_non_nop") is not None
        else None,
        # schema 1.2: atalla-inference packs with the compiler's packetizer
        # (compile_kernels.py: ir_to_object(packetize=True)). The ELF is not audited
        # statically here (ci/packet_legality.py reads .in images), so legality is
        # "not checked", never "legal"; atalla-sim does stop on a packet that breaks
        # its RTL contract, so a run with cycles executed only contract-clean packets.
        "packetizer": "compiler",
        "packet_rtl_legal": None,
        "packet_rows_checked": None,
        "packet_violating_rows": None,
        "packet_rule_counts": None,
        "packet_legality": None,
        # schema 1.3: run_graph.py size parameters and per-phase host seconds; the
        # ELF path is not built by run_graph.py and does not time those phases
        "model_size": None,
        "host_compile_s": None,
        "host_sim_s": None,
        "host_compile_cpu_s": None,
        "host_sim_cpu_s": None,
        # external traffic: functional sim SDMA bytes
        "bytes_loaded": loaded,
        "bytes_written": stored,
        "bytes_loaded_sp0": fperf.get("bytes_loaded_sp0"),
        "bytes_loaded_sp1": fperf.get("bytes_loaded_sp1"),
        "bytes_stored_sp0": fperf.get("bytes_stored_sp0"),
        "bytes_stored_sp1": fperf.get("bytes_stored_sp1"),
        "bytes_total": (loaded + stored) if loaded is not None and stored is not None else None,
        # compute work: counted by the functional sim (not analytic)
        "flops": flops,
        "arithmetic_intensity": _div(flops, (loaded or 0) + (stored or 0)) if flops is not None else None,
        "emulated_layer_count": len(layers),
        "elapsed_s_run_graph": None,
        "elapsed_s_wall": config.get("elapsed_s"),
        # timing: atalla-sim (cycle-accurate)
        "cycles": cycles,
        "stalls": stalls,
        "coverage_emulated": n_bind if manifest.get("kernel_coverage") else None,
        "coverage_numpy": 0 if manifest.get("kernel_coverage") else None,
        "coverage_passthrough": 0 if manifest.get("kernel_coverage") else None,
        "coverage_total_nodes": n_bind or None,
        "coverage_source": "kernel_manifest.bindings (kernel_coverage=%s)" % manifest.get("kernel_coverage"),
        "backend_values_seen": {"atalla-inference-elf": len(layers)},
    }
    for cls in RETIRED_CLASSES:
        s[f"dyn_retired_{cls}"] = fperf.get(f"dyn_retired_{cls}")
    for cls in ("matmul", "vector", "scalar"):
        s[f"flops_{cls}"] = fperf.get(f"flops_{cls}")
    s["flops_per_dyn_packet"] = _div(flops, dyn_pk)
    s["layers"] = layers

    repos = config.get("repos") or {}
    s["provenance"] = {
        # legacy keys
        "atalla_models_sha": (repos.get("atalla_models") or {}).get("sha"),
        "atalla_models_branch": (repos.get("atalla_models") or {}).get("branch"),
        "compiler_sha": (repos.get("compiler") or {}).get("sha"),
        "functional_sim_sha": (repos.get("functional_sim") or {}).get("sha"),
        "python": (meta.get("versions") or {}).get("python"),
        "torch": (meta.get("versions") or {}).get("torch"),
        "numpy": (meta.get("versions") or {}).get("numpy"),
        "hostname": config.get("hostname"),
        # inference stack
        "atalla_inference_sha": (repos.get("atalla_inference") or {}).get("sha"),
        "atalla_kernels_sha": (repos.get("atalla_kernels") or {}).get("sha"),
        "atalla_sim_sha": (repos.get("atalla_sim") or {}).get("sha"),
        "datasets_sha": (repos.get("datasets") or {}).get("sha"),
        "kernel_revision_in_manifest": manifest.get("kernel_revision"),
        "repos": portable_repos(repos),
        "elf_sha256": meta.get("elf_sha256") or (upstream or {}).get("elf_sha256"),
        "elf_bytes": meta.get("elf_bytes"),
        "dram_bytes": manifest.get("dram_bytes"),
        "compiler_opt_level": meta.get("compiler_opt_level"),
        "compiler_policy": meta.get("compiler_policy"),
        "ppci_imported_from": _relative_to_inference(meta.get("ppci_file"), repos),
        "atalla_sim_config": meta.get("atalla_sim_config"),
        "functional_sim_config": meta.get("functional_sim_config"),
        "weights": config.get("weights"),
        "image": config.get("image"),
    }

    stack: dict = {
        "schema_version": SCHEMA_VERSION,
        "pass_by_check": passes,
        "attribution": attr_meta,
        "functional": {
            "packets": dyn_pk,
            "upstream_reported_packets": {k: v.get("packets") for k, v in inf.items()
                                          if v.get("packets") is not None} or None,
            "perf": fperf or None,
            "elapsed_s": (meta.get("timings") or {}).get("functional_s"),
        },
        "cycle_accurate": None,
        "inference": inf or None,
        "accuracy": {
            "atol": (upstream or rep_ca or rep_fn or {}).get("atol"),
            "rtol": (upstream or rep_ca or rep_fn or {}).get("rtol"),
            "layers_total": len(layers),
            "layers_passed": sum(1 for r in layers if r.get("passed")),
            "min_cosine": min((r["cos_sim"] for r in layers if r.get("cos_sim") is not None),
                              default=None),
            "max_abs_error_any_layer": max((r["max_abs_error"] for r in layers
                                            if r.get("max_abs_error") is not None), default=None),
            "bit_exact_functional_vs_cycle_all_layers":
                (rep_fn or {}).get("bit_exact_vs_cycle_accurate_all"),
            "sb_matches_upstream_report": (rep_ca or {}).get("matches_upstream_numerical_report"),
        },
    }
    if perf:
        mix = perf.get("instruction_mix") or {}
        stack["cycle_accurate"] = {
            "cycles": perf.get("cycles"),
            "upstream_reported_cycles": (upstream or {}).get("cycles")
            if upstream else {k: v.get("cycles") for k, v in inf.items()
                              if v.get("cycles") is not None} or None,
            "cycle_breakdown": breakdown,
            "cycle_shares": cycle_shares(breakdown, perf.get("cycles")),
            "unit_busy": perf.get("unit_busy"),
            "unit_utilisation": unit_utilisation(perf.get("unit_busy"), perf.get("cycles")),
            "instruction_mix": mix,
            "instruction_mix_by_unit": group_mix(mix),
            "issue": perf.get("issue"),
            "memory": perf.get("memory"),
            "work": perf.get("work"),
            "cycles_by_function": (profile or {}).get("by_function"),
            "top_packets": (profile or {}).get("top_packets"),
            "elapsed_s": (meta.get("timings") or {}).get("cycle_accurate_s"),
        }
    ca_issue = (perf or {}).get("issue") or {}
    ca_work = (perf or {}).get("work") or {}
    attr = _load(raw, "sb_layer_attribution.json") or {}
    nn = fperf.get("packets_executed_non_nop")
    fv = None
    if fperf.get("flops_vector") is not None and fperf.get("flops_matmul") is not None:
        fv = fperf["flops_vector"] + fperf["flops_matmul"]

    def same(a, b):
        return None if a is None or b is None else a == b

    # Independent counters of the two simulators that should agree for one ELF.
    stack["cross_checks"] = {
        "functional_non_nop_packets": nn,
        "cycle_accurate_packets_issued": ca_issue.get("packets"),
        "packets_equal": same(nn, ca_issue.get("packets")),
        "functional_instructions_retired": retired,
        "cycle_accurate_ops_issued": ca_issue.get("ops"),
        "ops_equal": same(retired, ca_issue.get("ops")),
        "functional_flops_vector_plus_matmul": fv,
        "cycle_accurate_flops_lanes_plus_array": ca_work.get("flops"),
        "flops_equal": same(fv, ca_work.get("flops")),
        "layer_cycles_plus_glue_plus_halt": (attr.get("cycle_accurate") or {}).get("total_cycles"),
        "layer_cycle_sum_equals_cycles": same((attr.get("cycle_accurate") or {}).get("total_cycles"), cycles),
    }
    s["dyn_packets_non_nop"] = nn
    s.update(_v14_fields(s, targets, meta, repos,
                         {"upstream": upstream, "sb_cycle": rep_ca, "sb_functional": rep_fn}, perf, profile))
    s["inference_stack"] = stack
    for n in meta.get("notes") or []:
        if n not in notes:
            notes.append(n)
    for e in meta.get("errors") or []:
        last = str(e).strip().splitlines()[-1] if str(e).strip() else ""
        if last:
            notes.append("runner error (the stack runner exited non-zero): " + last)
    s["notes"] = notes
    return s


LAYER_CSV_COLUMNS = [
    "call_index", "node", "op", "abi_symbol", "library_source", "shape", "passed",
    "cos_sim", "max_abs_error", "mean_abs_error", "rel_l2", "rel_max",
    "bit_exact_functional_vs_cycle", "cycles", "cycle_share", "ca_packets_issued",
    "ca_ops_issued", "dyn_packets", "retired_instructions", "bytes_loaded",
    "bytes_written", "flops", "flops_matmul", "flops_vector", "flops_scalar",
    "icache_fills", "dram_bytes", "array_mac_ops",
]


def write_layers_csv(summary: dict, path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(LAYER_CSV_COLUMNS)
        for r in summary.get("layers", []):
            w.writerow(["x".join(map(str, r[c])) if c == "shape" and r.get(c) else r.get(c)
                        for c in LAYER_CSV_COLUMNS])


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(description="Re-ingest an existing run directory "
                                            "(raw/ + config.json -> summary.json, layers.csv)")
    p.add_argument("run_dir")
    a = p.parse_args(argv)
    run = Path(a.run_dir)
    config = json.loads((run / "config.json").read_text()) if (run / "config.json").is_file() else {}
    s = summarize(run / "raw", config)
    (run / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
    write_layers_csv(s, run / "layers.csv")
    print(f"{run}: cycles={s['cycles']} dyn_packets={s['dyn_packets']} "
          f"strict_pass={s['strict_pass']} layers={len(s['layers'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
