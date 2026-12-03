#!/usr/bin/env python
"""Collect size-sweep run folders into one table (Markdown + JSON).

Each run folder is one ``bench/run_benchmark.py`` run (``summary.json`` +
``metrics.json``).  For every run this prints one row: size, verdict, end-to-end
accuracy, the node with the largest rel-L2, FLOPs, packets, SDMA bytes, host time
and coverage.  Used for docs/size_limits_2026-11-29.md.

    python bench/collect_size_sweep.py RUN_ROOT [RUN_ROOT ...] [--json OUT.json] [--md OUT.md]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def _size_label(summary: dict) -> str:
    size = summary.get("model_size") or summary.get("model_config") or {}
    if isinstance(size, dict) and size.get("tokens") is not None:
        label = f"N={size['tokens']} D={size['dim']}"
        if size.get("hidden"):
            label += f" H={size['hidden']}"
        if size.get("blocks", 1) != 1:
            label += f" x{size['blocks']}"
        return label
    if summary.get("scale") is not None:
        return f"scale {summary['scale']:g}"
    return "-"


def _worst(layers: list) -> tuple:
    scored = [(r.get("rel_l2"), r.get("node")) for r in layers if r.get("rel_l2") is not None]
    if not scored:
        return None, None
    nan = [n for v, n in scored if isinstance(v, float) and math.isnan(v)]
    if nan:
        return nan[0], float("nan")
    v, n = max(scored)
    return n, v


def collect(run_dir: Path) -> dict | None:
    sp = run_dir / "summary.json"
    if not sp.exists():
        return None
    s = json.loads(sp.read_text())
    m = {}
    if (run_dir / "metrics.json").exists():
        m = json.loads((run_dir / "metrics.json").read_text())
    km = m.get("kernel_metrics") or []

    def host(key):
        if s.get(key) is not None:
            return s[key]
        vals = [k.get(key) for k in km if k.get(key) is not None]
        return round(sum(vals), 3) if vals else None

    tree = None
    if (run_dir / "config.json").exists():
        git = (json.loads((run_dir / "config.json").read_text()).get("git") or {}).get("atalla_models") or {}
        tree = f"{git.get('short_sha')}{' (dirty)' if git.get('dirty') else ''}"
    worst_node, worst_rel = _worst(s.get("layers") or [])
    first_over = next((r.get("node") for r in (s.get("layers") or [])
                       if r.get("rel_l2") is not None and not (r["rel_l2"] <= 0.02)), None)
    return {
        "run_id": s.get("run_id"), "model": s.get("model"), "tag": s.get("tag"),
        "size": _size_label(s), "flags": (s.get("flags") or "").strip(),
        "verdict": s.get("verdict"), "strict_pass": s.get("strict_pass"),
        "returncode": s.get("run_returncode"),
        "final_cosine": s.get("final_cosine"), "rel_l2": s.get("rel_l2"), "rel_max": s.get("rel_max"),
        "worst_node": worst_node, "worst_node_rel_l2": worst_rel, "first_node_over_0.02": first_over,
        "flops": s.get("flops"), "sched_packets": s.get("sched_packets"),
        "dyn_packets": s.get("dyn_packets"), "retired_instructions": s.get("retired_instructions"),
        "bytes_loaded": s.get("bytes_loaded"), "bytes_written": s.get("bytes_written"),
        "coverage": [s.get("coverage_emulated"), s.get("coverage_numpy"), s.get("coverage_passthrough")],
        "host_compile_cpu_s": host("host_compile_cpu_s"), "host_sim_cpu_s": host("host_sim_cpu_s"),
        "host_compile_s": host("host_compile_s"), "host_sim_s": host("host_sim_s"),
        "elapsed_s_wall": s.get("elapsed_s_wall"),
        "seed": s.get("seed"), "tree": tree,
        "atalla_models_sha": (s.get("provenance") or {}).get("atalla_models_sha"),
        "compiler_sha": (s.get("provenance") or {}).get("compiler_sha"),
        "functional_sim_sha": (s.get("provenance") or {}).get("functional_sim_sha"),
    }


def _n(v, fmt="{:,.0f}"):
    return "-" if v is None else fmt.format(v)


def markdown(rows: list) -> str:
    head = ("| Model | Size | Flags | Verdict | cos | rel-L2 | rel-max | Worst node (rel-L2) | FLOPs | "
            "Static pkts | Dyn pkts | Bytes loaded / written | E / N / P | Compile CPU s | Sim CPU s | Wall s | Tree | Run id |")
    out = [head, "|" + "---|" * (head.count("|") - 1)]
    for r in rows:
        worst = "-" if r["worst_node"] is None else f"{r['worst_node']} ({r['worst_node_rel_l2']:.4g})"
        verdict = {"pass": "PASS", "fail": "**FAIL**", "relaxed_pass": "relaxed"}.get(r["verdict"], str(r["verdict"]))
        out.append("| " + " | ".join([
            str(r["model"]), r["size"], r["flags"] or "-", verdict,
            _n(r["final_cosine"], "{:.6f}"), _n(r["rel_l2"], "{:.4g}"), _n(r["rel_max"], "{:.4g}"), worst,
            _n(r["flops"]), _n(r["sched_packets"]), _n(r["dyn_packets"]),
            f"{_n(r['bytes_loaded'])} / {_n(r['bytes_written'])}",
            " / ".join(str(c) for c in r["coverage"]),
            _n(r["host_compile_cpu_s"], "{:.0f}"), _n(r["host_sim_cpu_s"], "{:.0f}"),
            _n(r["elapsed_s_wall"], "{:.0f}"), str(r.get("tree")), str(r["run_id"]),
        ]) + " |")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+", help="run folders, or folders containing run folders")
    ap.add_argument("--json", default=None)
    ap.add_argument("--md", default=None)
    args = ap.parse_args(argv)
    dirs = []
    for root in args.roots:
        root = Path(root)
        dirs += [root] if (root / "summary.json").exists() else sorted(p for p in root.iterdir() if p.is_dir())
    rows = [r for r in (collect(d) for d in dirs) if r is not None]
    rows.sort(key=lambda r: (r["model"] or "", r["flags"], r["flops"] or 0))
    text = markdown(rows)
    print(text)
    if args.md:
        Path(args.md).write_text(text)
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
