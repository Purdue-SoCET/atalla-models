#!/usr/bin/env python
"""Atalla benchmark harness (Sprint 2/4 deliverable).

Runs atalla-graph/run_graph.py in validate mode for one model, captures the
full log, records provenance (git SHAs of the worktree + submodules, library
versions, host, timestamp, elapsed time) and derives the Sprint-2 metrics
table columns from the metrics.json that run_graph.py emits.

Outputs (under --out-root/<model>__<tag>__<YYYYMMDD-HHMM>/):
    run.log        stdout+stderr of run_graph.py
    config.json    provenance + exact command
    metrics.json   raw run_graph.py --metrics-json output
    layers.csv     raw run_graph.py --layer-metrics-csv output
    summary.json   Sprint-2 columns + per-layer rows (null for missing keys);
                   carries "schema_version" (field table: docs/benchmark_metrics.md)
    out/           run_graph.py --out-dir artifacts (graph, .c, .s, .in ...)

Example:
    python bench/run_benchmark.py --model basic --tag strict-chained
    python bench/run_benchmark.py --model basic --tag relaxed \
        --extra-args="--relaxed-end"     # note the "=": argparse needs it when the value starts with "--"

Verdict / exit code: run_graph.py enforces the strict end-to-end gate by default
(cos >= 0.999, rel_l2 <= 0.02, relmax <= 0.05) and exits 1 when it fails; this
harness returns that code and still writes config.json / summary.json, so a
failing run is recorded with ``strict_pass: false``, ``verdict: "fail"`` and
``run_returncode: 1``. Packet legality is part of that gate: the default packetizer
is the compiler's, every image is audited, and a violating row fails the run.
``--env ATALLA_PACKETIZER=legacy`` is the explicit opt-in to the old scheduler; such
a run is recorded with ``packet_rtl_legal: false`` and a note. ``--extra-args="--relaxed-end"`` restores the old exit-0
"RELAXED PASS" behaviour for output cos > 0.95; the run is then recorded with
``verdict: "relaxed_pass"`` and ``output_check.verdict: "fail"`` (the strict
thresholds the check names were missed), never as a pass.

Compiler and functional simulator: ``ATALLA_COMPILER_PATH`` / ``ATALLA_SIM_PATH`` when
set, else the two submodule directories, else ``checkouts.compiler`` /
``checkouts.functional_sim`` of the unified harness's config file
(bench/harness.local.toml or ``$ATALLA_BENCH_CONFIG``; see docs/HARNESS.md). When none
of these has them the script stops with exit code 2 before creating anything.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import platform
import shlex
import socket
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
GRAPH_DIR = REPO_ROOT / "atalla-graph"
DEFAULT_OUT_ROOT = REPO_ROOT / "docs" / "baselines"
DEFAULT_PYTHON = sys.executable

SUBMODULES = {
    "atalla_models": REPO_ROOT,
    "compiler": REPO_ROOT / "aihw-ppci-compiler",
    "functional_sim": REPO_ROOT / "functional_sim",
}

# kernel_metrics[].backend value -> coverage bucket
BACKEND_BUCKET = {
    "emulator": "emulated",
    "emu": "emulated",
    "atalla": "emulated",
    "numpy": "numpy",
    "reference": "numpy",
    "passthrough": "passthrough",
    "pytorch": "passthrough",
    "torch": "passthrough",
    "ref": "passthrough",
}

# Version of the summary.json layout. Field table and bump rules:
# docs/benchmark_metrics.md ("summary.json schema"). Bump MINOR when a field is
# added, MAJOR when a field is removed, renamed or changes meaning/units.
# Run folders written before 2026-11-29 have no "schema_version" key; readers
# should treat a missing key as "0" (same fields as 1.0 minus the key itself).
# 1.2 (2026-11-29): packetizer + packet-legality fields (packetizer, packet_rtl_legal,
#   packet_rows_checked, packet_violating_rows, packet_rule_counts, packet_legality,
#   sched_packets_empty, dyn_packets_non_nop, per-layer packet_violating_rows and
#   dyn_packets_non_nop); the default packetizer
#   changed from legacy to compiler, so packet counts are not comparable with <= 1.1
#   rows unless those were run with ATALLA_PACKETIZER=compiler.
#   The same day the size work (branch close/size-push) also called its additions
#   1.2: model_size, host_compile_s, host_sim_s, host_compile_cpu_s, host_sim_cpu_s.
#   A committed "1.2" row therefore has one of the two field sets, not both
#   (docs/baselines-size-2026-11-29: size/host fields, legacy packetizer;
#   docs/baselines-2026-11-29-legal: packet fields).
# 1.3 (2026-11-30): the union of both 1.2 field sets; nothing removed or renamed.
# 1.4 (2026-12-02): eleven keys for the unified harness (bench/atalla_bench.py): path, target,
#   run_group, leg_status, leg_status_reason, opt_level, program, tools, target_metrics,
#   output_check, cross_checks. Nothing removed or renamed; a stand-alone run of this
#   script is path "fx", target "fsim", run_group null. Layout: bench/harness/schema.py.
SUMMARY_SCHEMA_VERSION = "1.4"

RETIRED_CLASSES = [
    "branch_control", "sdma", "scalar_mem", "scalar_alu",
    "vector_mem", "vector_alu", "gemm_systolic", "move_convert",
]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _git(repo: Path, *args: str) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                           text=True, timeout=20)
        if r.returncode != 0:
            return None
        return r.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def effective_dirs(env=None) -> dict:
    """The directories run_graph.py will really use: ``ATALLA_COMPILER_PATH`` /
    ``ATALLA_SIM_PATH`` when they point at a compiler / functional simulator, else the
    submodule directories (same rule as atalla-graph/codegen/c_emitter.py and run_graph.py)."""
    env = os.environ if env is None else env
    dirs = dict(SUBMODULES)
    comp = env.get("ATALLA_COMPILER_PATH")
    if comp and (Path(comp) / "atalla_cc").exists():
        dirs["compiler"] = Path(comp)
    sim = env.get("ATALLA_SIM_PATH")
    if sim and (Path(sim) / "src").exists():
        dirs["functional_sim"] = Path(sim)
    return dirs


TOOLCHAIN = {      # name -> (environment variable, marker inside the directory, harness config key)
    "compiler": ("ATALLA_COMPILER_PATH", "atalla_cc", "checkouts.compiler"),
    "functional_sim": ("ATALLA_SIM_PATH", "src", "checkouts.functional_sim"),
}


def toolchain_env(env=None, config_file=None) -> tuple[dict, list[str], list[str]]:
    """Where run_graph.py will find the compiler and the functional simulator.

    Returns ``(env, notes, missing)``. Order per tool: the environment variable, the
    submodule directory, then the unified harness's config file, so this script and
    ``bench/atalla_bench.py`` behave the same in one checkout. ``missing`` names the
    tools that none of the three provides."""
    env = dict(os.environ if env is None else env)
    notes, missing, cfg, cfg_error = [], [], None, None

    def has(directory, marker) -> bool:
        return bool(directory) and (Path(directory) / marker).exists()

    for name, (var, marker, key) in TOOLCHAIN.items():
        if has(env.get(var), marker) or has(SUBMODULES[name], marker):
            continue
        if cfg is None and cfg_error is None:
            try:
                if str(REPO_ROOT) not in sys.path:
                    sys.path.insert(0, str(REPO_ROOT))
                from bench.harness import config as hconfig
                cfg = hconfig.load(config_file, env=env)
            except Exception as e:  # noqa: BLE001  (a broken config must not hide the real problem)
                cfg_error = f"{type(e).__name__}: {e}"
        value = cfg.get(key) if cfg is not None else None
        if has(value, marker):
            env[var] = str(value)
            notes.append(f"{name}: the submodule directory is empty and {var} is not set; using {key} "
                         f"from the harness config ({cfg.config_file.name if cfg.config_file else 'discovery'})")
        else:
            missing.append(name)
    if missing and cfg_error:
        notes.append("the harness config could not be read: " + cfg_error)
    return env, notes, missing


def toolchain_error(missing: list[str]) -> str:
    lines = ["error: cannot run: " + " and ".join(
        {"compiler": "the AtallaC compiler", "functional_sim": "the functional simulator"}[m] for m in missing)
        + " not found."]
    for m in missing:
        var, marker, key = TOOLCHAIN[m]
        lines.append(f"  {m}: no {marker}/ in ${var}, in the submodule directory "
                     f"{SUBMODULES[m].name}/ (empty: submodules not initialised?), or in {key} of the harness config")
    lines.append("  fix: `git submodule update --init`, or export ATALLA_COMPILER_PATH / ATALLA_SIM_PATH, or set "
                 "checkouts.compiler / checkouts.functional_sim in bench/harness.local.toml "
                 "(bench/harness.example.toml; `bench/atalla_bench.py doctor` shows what is resolved)")
    return "\n".join(lines)


def git_provenance(env=None) -> dict:
    """SHA / branch / dirty flag of each effective directory, and only when that
    directory is the top level of its own checkout: ``git -C`` on an empty submodule
    directory would otherwise report the parent repository's commit."""
    prov = {}
    for name, path in effective_dirs(env).items():
        top = _git(path, "rev-parse", "--show-toplevel")
        own = top is not None and Path(top).resolve() == Path(path).resolve()
        prov[name] = {
            "path": str(path),
            "sha": _git(path, "rev-parse", "HEAD") if own else None,
            "short_sha": _git(path, "rev-parse", "--short", "HEAD") if own else None,
            "branch": _git(path, "rev-parse", "--abbrev-ref", "HEAD") if own else None,
            "dirty": bool(_git(path, "status", "--porcelain", "--untracked-files=no")) if own else None,
        }
    return prov


def fx_opt_level(compiler_dir: Path | None) -> tuple[str | None, str | None]:
    """(opt level, note). Read from the compile call, never guessed: atalla-graph's
    ``compile_c`` runs ``python -m ppci atalla_cc`` and, when it passes no ``-O``, the
    level is the default of the compiler CLI's ``-O`` option."""
    try:
        src = (GRAPH_DIR / "codegen" / "c_emitter.py").read_text(errors="replace")
        call = re.search(r'"-m",\s*"ppci",\s*"atalla_cc"(.*?)\]', src, re.S)
        if call is None:
            return None, "opt_level: the ppci atalla_cc call was not found in codegen/c_emitter.py"
        explicit = re.search(r'"-O(\w)?"(?:\s*,\s*"(\w)")?', call.group(1))
        if explicit and (explicit.group(1) or explicit.group(2)):
            return "O" + (explicit.group(1) or explicit.group(2)), None
        cli = (Path(compiler_dir) / "ppci" / "cli" / "compile_base.py").read_text(errors="replace")
        default = re.search(r'"-O".*?default\s*=\s*"(\w)"', cli, re.S)
        if default:
            return "O" + default.group(1), None
        return None, "opt_level: no default for -O found in the compiler's ppci/cli/compile_base.py"
    except (OSError, TypeError) as e:
        return None, f"opt_level could not be determined ({type(e).__name__})"


def node_images(run_dir: Path, metrics: dict) -> dict:
    """The per-node programs the functional sim executed: ``out/<node>.in`` of every
    emulated node. ``sha256`` is the SHA-256 of the sorted ``name:sha256`` lines."""
    rows = []
    for k in metrics.get("kernel_metrics") or []:
        if str(k.get("backend", "")).lower() not in ("emulator", "emu", "atalla"):
            continue
        p = Path(run_dir) / "out" / f"{k.get('name')}.in"
        if p.is_file():
            data = p.read_bytes()
            rows.append({"name": k.get("name"), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
    lines = sorted(f"{r['name']}:{r['sha256']}" for r in rows)
    return {"images": rows,
            "sha256": hashlib.sha256("\n".join(lines).encode()).hexdigest() if rows else None,
            "bytes": sum(r["bytes"] for r in rows) if rows else None}


def lib_versions() -> dict:
    v = {"python": platform.python_version(), "python_exe": sys.executable}
    for mod in ("torch", "numpy"):
        try:
            m = __import__(mod)
            v[mod] = getattr(m, "__version__", None)
        except Exception:  # noqa: BLE001
            v[mod] = None
    return v


def _get(d, *keys, default=None):
    """Nested, null-safe lookup."""
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _safe_div(a, b):
    try:
        if a is None or b in (None, 0):
            return None
        return a / b
    except Exception:  # noqa: BLE001
        return None


def coverage(metrics: dict) -> dict:
    """Coverage = how many graph nodes ran on each backend."""
    stats = metrics.get("stats") or {}
    km = metrics.get("kernel_metrics") or []
    counted = {"emulated": 0, "numpy": 0, "passthrough": 0, "other": 0}
    seen_backends = {}
    for k in km:
        b = str(k.get("backend", "")).lower()
        seen_backends[b] = seen_backends.get(b, 0) + 1
        counted[BACKEND_BUCKET.get(b, "other")] += 1
    # run_graph.py's own stats block is authoritative (it also counts nodes
    # that never make it into kernel_metrics, e.g. passthrough nodes).
    return {
        "coverage_emulated": stats.get("emulated", counted["emulated"]),
        "coverage_numpy": stats.get("numpy", counted["numpy"]),
        "coverage_passthrough": stats.get("passthrough", counted["passthrough"]),
        "coverage_total_nodes": stats.get("total"),
        "coverage_source": "metrics.stats" if stats else "kernel_metrics.backend",
        "backend_values_seen": seen_backends,
    }


def layer_rows(metrics: dict) -> list[dict]:
    rows = []
    for k in metrics.get("kernel_metrics") or []:
        row = {
            "node": k.get("name"),
            "op": k.get("op"),
            "backend": k.get("backend"),
            "shape": k.get("shape"),
            "elems": k.get("elems"),
            "cos_sim": k.get("cos_sim"),
            "rel_l2": k.get("rel_l2_error"),
            "rel_max": k.get("rel_max_abs_error"),
            "max_abs_error": k.get("max_abs_error"),
            "sched_packets": k.get("sched_packets"),
            "dyn_packets": k.get("packets_executed", k.get("packets")),
            "dyn_packets_non_nop": k.get("packets_executed_non_nop"),
            "retired_instructions": k.get("instructions_executed", k.get("instructions")),
            "static_fill": k.get("sched_slot_efficiency"),
            "bytes_loaded": k.get("bytes_loaded"),
            "bytes_written": k.get("bytes_written"),
            "bytes_loaded_sp0": k.get("bytes_loaded_sp0"),
            "bytes_loaded_sp1": k.get("bytes_loaded_sp1"),
            "bytes_stored_sp0": k.get("bytes_stored_sp0"),
            "bytes_stored_sp1": k.get("bytes_stored_sp1"),
            "flops": k.get("flops_total"),
            "flops_matmul": k.get("flops_matmul"),
            "flops_vector": k.get("flops_vector"),
            "flops_scalar": k.get("flops_scalar"),
            "arithmetic_intensity": k.get("arithmetic_intensity"),
            "map_kind": k.get("map_kind"),
            "packet_violating_rows": k.get("packet_violating_rows"),
        }
        for c in RETIRED_CLASSES:
            row[f"dyn_retired_{c}"] = k.get(f"dyn_retired_{c}")
        rows.append(row)
    return rows


def summarize(metrics: dict, config: dict) -> dict:
    agg = metrics.get("aggregate_metrics") or {}
    e2e = metrics.get("end_to_end") or {}
    # Absent on a metrics.json written before schema 1.2 (and on a run that died
    # before writing one): every packet field is then None, never "legal".
    leg = metrics.get("packet_legality") or {}
    dyn_pk = agg.get("total_emu_packets")
    retired = agg.get("total_emu_instructions_retired")
    s = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "run_id": config.get("run_id"),
        "model": config.get("model"),
        "model_class": metrics.get("model"),
        "tag": config.get("tag"),
        "scale": config.get("scale"),
        "model_size": metrics.get("model_size"),
        "seed": config.get("seed_effective"),
        "seed_requested": config.get("seed"),
        "validate_inputs": metrics.get("validate_inputs"),
        "flags": (config.get("extra_args") or "") + ("".join(f" {k}={v}" for k, v in (config.get("env") or {}).items())),
        "timestamp_utc": config.get("timestamp_utc"),
        "strict_pass": metrics.get("strict_pass"),
        "strict_fail_reasons": metrics.get("strict_fail_reasons"),
        "strict_enforced": metrics.get("strict_end_to_end"),
        "verdict": metrics.get("verdict"),
        "run_returncode": config.get("returncode"),
        # accuracy
        "final_cosine": e2e.get("cos_sim"),
        "rel_l2": e2e.get("rel_l2_error"),
        "rel_max": e2e.get("rel_max_abs_error"),
        "max_abs_error": e2e.get("max_abs_error"),
        # packet work
        "sched_packets": agg.get("total_sched_packets"),
        "sched_slots_filled": agg.get("total_sched_slots_filled"),
        "dyn_packets": dyn_pk,
        "dyn_packets_non_nop": agg.get("total_emu_packets_non_nop"),
        "retired_instructions": retired,
        "static_fill": agg.get("aggregate_static_slot_efficiency"),
        "dynamic_fill": agg.get("aggregate_dynamic_slot_efficiency"),
        "sched_slot_histogram": agg.get("aggregate_sched_slot_histogram"),
        "sched_packets_empty": agg.get("sched_packets_empty"),
        # packet legality (codegen/packet_legality.py; docs/packet_legality.md)
        "packetizer": leg.get("packetizer"),
        "packet_rtl_legal": leg.get("rtl_legal"),
        "packet_rows_checked": leg.get("rows_checked"),
        "packet_violating_rows": leg.get("violating_rows"),
        "packet_rule_counts": leg.get("per_rule"),
        "packet_legality": leg or None,
        # external traffic
        "bytes_loaded": agg.get("total_bytes_loaded"),
        "bytes_written": agg.get("total_bytes_written"),
        "bytes_loaded_sp0": agg.get("total_bytes_loaded_sp0"),
        "bytes_loaded_sp1": agg.get("total_bytes_loaded_sp1"),
        "bytes_stored_sp0": agg.get("total_bytes_stored_sp0"),
        "bytes_stored_sp1": agg.get("total_bytes_stored_sp1"),
        "bytes_total": agg.get("total_bytes_memory_traffic"),
        # compute work
        "flops": agg.get("total_flops"),
        "arithmetic_intensity": agg.get("aggregate_arithmetic_intensity"),
        "emulated_layer_count": agg.get("emulated_layer_count"),
        # timing (functional sim has no cycle model)
        "elapsed_s_run_graph": metrics.get("elapsed_s"),
        "elapsed_s_wall": config.get("elapsed_s"),
        # host seconds summed over emulated nodes (wall and CPU; null before 2026-11-29)
        "host_compile_s": _get(metrics, "host_time", "host_compile_s"),
        "host_sim_s": _get(metrics, "host_time", "host_sim_s"),
        "host_compile_cpu_s": _get(metrics, "host_time", "host_compile_cpu_s"),
        "host_sim_cpu_s": _get(metrics, "host_time", "host_sim_cpu_s"),
        "cycles": None,
        "stalls": None,
    }
    s.update(coverage(metrics))
    for c in RETIRED_CLASSES:
        s[f"dyn_retired_{c}"] = agg.get(f"total_dyn_retired_{c}")
    # compute-class FLOPs rolled up from per-layer rows
    km = metrics.get("kernel_metrics") or []
    for cls in ("matmul", "vector", "scalar"):
        vals = [k.get(f"flops_{cls}") for k in km if k.get(f"flops_{cls}") is not None]
        s[f"flops_{cls}"] = sum(vals) if vals else None
    s["flops_per_dyn_packet"] = _safe_div(s["flops"], dyn_pk)
    s["layers"] = layer_rows(metrics)
    s["provenance"] = {
        "atalla_models_sha": _get(config, "git", "atalla_models", "sha"),
        "atalla_models_branch": _get(config, "git", "atalla_models", "branch"),
        "compiler_sha": _get(config, "git", "compiler", "sha"),
        "functional_sim_sha": _get(config, "git", "functional_sim", "sha"),
        "python": _get(config, "versions", "python"),
        "torch": _get(config, "versions", "torch"),
        "numpy": _get(config, "versions", "numpy"),
        "hostname": config.get("hostname"),
    }
    s.update(_v14_fields(metrics, config, s))
    return s


def _tool(cfg: dict, repo: str, **extra):
    g = _get(cfg, "git", repo) or {}
    if not g.get("sha") and not extra:
        return None
    return {"sha": g.get("sha"), "short_sha": g.get("short_sha"), "branch": g.get("branch"),
            "dirty": g.get("dirty"), **extra}


def output_verdict(verdict, strict_fail_reasons=None) -> dict:
    """run_graph.py's end-to-end verdict -> ``output_check`` verdict and reason.

    The output check names the strict thresholds (cos >= 0.999, rel-L2 <= 0.02,
    rel-max <= 0.05, packet legality), so only run_graph's ``pass`` is a pass. A
    ``relaxed_pass`` missed them (only final cosine > 0.95 held) and is recorded as
    ``fail`` with that reason; the top-level ``verdict`` key keeps run_graph's own word.
    An unknown value is ``not_checked``, never a pass."""
    strict_miss = "; ".join(strict_fail_reasons or []) or "no reason recorded by run_graph.py"
    if verdict == "pass":
        return {"verdict": "pass", "reason": None}
    if verdict == "fail":
        return {"verdict": "fail", "reason": "strict thresholds missed: " + strict_miss}
    if verdict == "relaxed_pass":
        return {"verdict": "fail",
                "reason": "strict thresholds missed: %s; only the relaxed gate (final cosine > 0.95) "
                          "passed, which is not what this check asserts" % strict_miss}
    return {"verdict": "not_checked", "reason": "unknown run_graph verdict %r" % (verdict,)}


def _v14_fields(metrics: dict, config: dict, s: dict) -> dict:
    """The schema-1.4 keys for a stand-alone FX run on the functional simulator."""
    ran = bool(metrics.get("kernel_metrics")) or bool(metrics.get("end_to_end"))
    prog = config.get("program") or {}
    n = len(prog.get("images") or []) or s.get("emulated_layer_count")
    verdict = metrics.get("verdict")
    if not ran:
        check = {"verdict": "not_checked", "reason": "the run produced no metrics.json"}
    elif verdict is None:
        check = {"verdict": "not_checked",
                 "reason": "run_graph.py reported no end-to-end verdict (oracle inputs or an old run_graph.py)"}
    else:
        check = output_verdict(verdict, metrics.get("strict_fail_reasons"))
    return {
        "path": "fx",
        "target": "fsim",
        "run_group": None,
        "leg_status": "ran" if ran else "failed",
        "leg_status_reason": None if ran else "run_graph.py wrote no usable metrics.json (see run.log)",
        "opt_level": config.get("opt_level"),
        "program": {"kind": "fx-node-images", "builder": "atalla-graph/run_graph.py --mode validate",
                    "linked": False, "count": n or 0, "sha256": prog.get("sha256"), "bytes": prog.get("bytes")},
        "tools": {
            "harness": _tool(config, "atalla_models"),
            "path_driver": _tool(config, "atalla_models", name="atalla-graph/run_graph.py"),
            "compiler": _tool(config, "compiler", name="aihw-ppci-compiler",
                              invocation="python -m ppci atalla_cc -m atalla -S (per node)"),
            "kernels": _tool(config, "atalla_models", name="atalla-graph/kernels (in-tree generators)"),
            "simulator": _tool(config, "functional_sim", name="atalla-functional-sim",
                               config="src.functional_sim.run, one program per emulated node"),
            "rtl": None,
        },
        "target_metrics": {"fsim": {
            "dyn_packets": s.get("dyn_packets"), "dyn_packets_non_nop": s.get("dyn_packets_non_nop"),
            "retired_instructions": s.get("retired_instructions"), "bytes_loaded": s.get("bytes_loaded"),
            "bytes_written": s.get("bytes_written"), "bytes_total": s.get("bytes_total"),
            "flops": s.get("flops"), "programs_run": s.get("emulated_layer_count"),
            "scope": ("sum over %s per-node programs, each from a cold start, host hand-off between nodes"
                      % (s.get("emulated_layer_count") if s.get("emulated_layer_count") is not None else "the")),
        }},
        "output_check": {
            "verdict": check["verdict"],
            "reference": "BF16 PyTorch output of the traced graph" if ran else None,
            "method": "run_graph.py end_to_end_verdict on the final output (cos >= 0.999, rel-L2 <= 0.02, "
                      "rel-max <= 0.05, packet legality)" if ran else None,
            "source": "atalla-graph/run_graph.py metrics.json",
            "atol": None, "rtol": None, "nodes_total": None, "nodes_passed": None, "failing_nodes": [],
            "final_cosine": s.get("final_cosine"),
            "reason": check["reason"],
        },
        "cross_checks": None,
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def build_cmd(args, run_dir: Path) -> list[str]:
    cmd = [args.python, "run_graph.py", "--model", args.model, "--mode", "validate",
           "--out-dir", str(run_dir / "out"),
           "--metrics-json", str(run_dir / "metrics.json"),
           "--layer-metrics-csv", str(run_dir / "layers.csv")]
    if args.scale is not None:
        cmd += ["--scale", str(args.scale)]
    if args.seed is not None:
        cmd += ["--seed", str(args.seed)]
    if args.quiet:
        cmd += ["--quiet"]
    if args.extra_args:
        cmd += shlex.split(args.extra_args)
    return cmd


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--scale", type=float, default=None)
    p.add_argument("--seed", type=int, default=None,
                   help="passed to run_graph.py --seed if it accepts it; "
                        "otherwise the run is retried without it and noted.")
    p.add_argument("--tag", default="default")
    p.add_argument("--extra-args", default="",
                   help="extra flags passed verbatim to run_graph.py, e.g. "
                        "'--strict-end --validate-inputs chained'")
    p.add_argument("--env", action="append", default=[], metavar="KEY=VAL",
                   help="extra environment variable for run_graph.py (repeatable), "
                        "e.g. --env ATALLA_SDPA_FLASH=1; recorded in config.json")
    p.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    p.add_argument("--run-dir", default=None,
                   help="explicit run directory (its basename becomes run_id); "
                        "default: <out-root>/<model>__<tag>__<YYYYMMDD-HHMM>")
    p.add_argument("--python", default=DEFAULT_PYTHON)
    p.add_argument("--quiet", action="store_true", help="pass --quiet to run_graph.py")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    stamp = _dt.datetime.now(_dt.timezone.utc)
    if args.run_dir:
        run_dir = Path(args.run_dir).resolve()
        run_id = run_dir.name
    else:
        run_id = f"{args.model}__{args.tag}__{stamp.strftime('%Y%m%d-%H%M')}"
        # resolved: run_graph.py runs with cwd = atalla-graph/, so a relative --out-root would
        # otherwise send its outputs there while this script looks for them here
        run_dir = Path(args.out_root).resolve() / run_id
    cmd = build_cmd(args, run_dir)
    extra_env = dict(kv.split("=", 1) for kv in args.env if "=" in kv)
    env, tool_notes, tool_missing = toolchain_env({**os.environ, **extra_env})

    if args.dry_run:
        print(f"cwd: {GRAPH_DIR}")
        if extra_env:
            print("env:", " ".join(f"{k}={v}" for k, v in extra_env.items()))
        print("cmd:", " ".join(shlex.quote(c) for c in cmd))
        print(f"run_dir: {run_dir}")
        return 0

    if tool_missing:
        print(toolchain_error(tool_missing), file=sys.stderr)
        for n in tool_notes:
            print("note:", n, file=sys.stderr)
        return 2
    run_dir.mkdir(parents=True, exist_ok=True)
    notes = list(tool_notes)
    t0 = time.time()
    log_path = run_dir / "run.log"

    def _run(c):
        with open(log_path, "ab") as lf:
            prefix = "".join(f"{k}={shlex.quote(v)} " for k, v in extra_env.items())
            lf.write(("$ " + prefix + " ".join(shlex.quote(x) for x in c) + "\n").encode())
            lf.flush()
            r = subprocess.run(c, cwd=str(GRAPH_DIR), stdout=lf, stderr=subprocess.STDOUT, env=env)
        return r.returncode

    rc = _run(cmd)
    # --seed may not exist yet in run_graph.py: retry without it, record note.
    if rc != 0 and args.seed is not None:
        log_txt = log_path.read_text(errors="replace")
        if "--seed" in log_txt and "unrecognized arguments" in log_txt:
            notes.append("run_graph.py rejected --seed; re-ran without it "
                         "(seed in config is the REQUESTED seed, run_graph.py "
                         "used its internal default seed=42).")
            cmd = [c for i, c in enumerate(cmd)
                   if not (c == "--seed" or (i > 0 and cmd[i - 1] == "--seed"))]
            rc = _run(cmd)
    elapsed = time.time() - t0

    metrics = {}
    mp = run_dir / "metrics.json"
    if mp.exists():
        try:
            metrics = json.loads(mp.read_text())
        except Exception as e:  # noqa: BLE001
            notes.append(f"metrics.json unreadable: {e}")
    else:
        notes.append("metrics.json not produced (run failed?)")

    shapes = [{"node": k.get("name"), "op": k.get("op"), "shape": k.get("shape")}
              for k in metrics.get("kernel_metrics") or []]

    config = {
        "run_id": run_id,
        "model": args.model,
        "model_class": metrics.get("model"),
        "tag": args.tag,
        "scale": args.scale,
        "seed": args.seed,
        "seed_effective": args.seed if not any("rejected --seed" in n for n in notes) else 42,
        "extra_args": args.extra_args,
        "env": extra_env,
        "mode": "validate",
        "validate_inputs": metrics.get("validate_inputs"),
        "command": " ".join(shlex.quote(c) for c in cmd),
        "cwd": str(GRAPH_DIR),
        "returncode": rc,
        "elapsed_s": round(elapsed, 3),
        "timestamp_utc": stamp.isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "versions": lib_versions(),
        "git": git_provenance(env),
        "shapes": shapes,
        "notes": notes,
    }
    config["opt_level"], opt_note = fx_opt_level(effective_dirs(env)["compiler"])
    if opt_note:
        notes.append(opt_note)
    config["program"] = node_images(run_dir, metrics)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    summary = summarize(metrics, config)
    if metrics and summary["packet_rtl_legal"] is not True:
        notes.append(
            f"packets are NOT RTL-legal (packetizer={summary['packetizer']}, "
            f"{summary['packet_violating_rows']} of {summary['packet_rows_checked']} rows violate "
            "the packet rules): sched_packets / dyn_packets / fill are not hardware numbers "
            "(docs/packet_legality.md)")
    summary["notes"] = notes
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"run_dir: {run_dir}")
    print(f"returncode={rc} elapsed={elapsed:.1f}s strict_pass={summary['strict_pass']} "
          f"verdict={summary['verdict']} "
          f"final_cosine={summary['final_cosine']} coverage E/N/P="
          f"{summary['coverage_emulated']}/{summary['coverage_numpy']}/{summary['coverage_passthrough']} "
          f"packetizer={summary['packetizer']} rtl_legal={summary['packet_rtl_legal']} "
          f"sched_pkts={summary['sched_packets']} dyn_pkts={summary['dyn_packets']} "
          f"dyn_pkts_non_nop={summary['dyn_packets_non_nop']} "
          f"retired={summary['retired_instructions']} bytes L/W={summary['bytes_loaded']}/{summary['bytes_written']} "
          f"flops={summary['flops']}")
    for n in notes:
        print("note:", n)
    return rc


if __name__ == "__main__":
    sys.exit(main())
