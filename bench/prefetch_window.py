#!/usr/bin/env python3
"""Prefetch window of each GEMM schedule, measured in *retired work*, not time.

For every ``scpad.ld`` the functional simulator retires, find the first later
``vreg.ld`` from the same scratchpad (the DMA's first consumer) and record:

* ``pkts``  - dynamic packets retired between the DMA and that consumer
* ``gemm``  - ``gemm.vv`` retired in between
* ``lwvi``  - ``lw.vi`` retired in between

These are the amounts of independent work an asynchronous DMA engine could
overlap with the transfer.  The functional simulator itself executes every DMA
instantly; whether the window hides any latency depends on DMA setup latency
and bandwidth, which only a timing model (atalla-sim / RTL) has.

Usage (from the worktree root, venv python):
    python bench/prefetch_window.py [--out runs/prefetch_window.json]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHAPES = [(64, 64, 64), (32, 32, 128), (32, 128, 32), (40, 20, 100)]
SCHEDS = ("baseline", "double_buffer", "four_sp")


def _load_test_module():
    p = ROOT / "tests" / "kernels" / "test_gemm_schedule.py"
    sys.path.insert(0, str(p.parent))
    spec = importlib.util.spec_from_file_location("_tgs", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _role(dram: int, reg: dict) -> str:
    if dram >= reg["Z"]:
        return "Z"
    if dram >= reg["C"]:
        return "C"
    if dram >= reg["W"]:
        return "W"
    return "A"


def _windows(events: list[dict], reg: dict) -> list[dict]:
    out = []
    for i, ev in enumerate(events):
        if ev["m"] != "scpad.ld" or "sid" not in ev:
            continue
        sid = ev["sid"]
        role = _role(ev["dram"], reg)
        gemm = lwvi = 0
        for ev2 in events[i + 1:]:
            if ev2["m"] == "gemm.vv":
                gemm += 1
            elif ev2["m"] == "lw.vi":
                lwvi += 1
            elif ev2["m"] == "vreg.ld" and ev2.get("sid") == sid:
                out.append({"sid": sid, "role": role, "first": len(out) == 0, "pkts": ev2["pkt"] - ev["pkt"], "gemm": gemm, "lwvi": lwvi})
                break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs" / "prefetch_window.json"))
    args = ap.parse_args()
    t = _load_test_module()
    rng = np.random.default_rng(42)
    result = {}
    with tempfile.TemporaryDirectory() as td:
        for M, N, K in SHAPES:
            A = t._bf16_round(rng.standard_normal((M, K)).astype(np.float32))
            W = t._bf16_round(rng.standard_normal((K, N)).astype(np.float32) * 0.2)
            for sched in SCHEDS:
                trace = Path(td) / f"hp_{sched}_{M}x{N}x{K}.jsonl"
                os.environ["FUNCTIONAL_SIM_HOTPATH_TRACE"] = "1"
                os.environ["FUNCTIONAL_SIM_HOTPATH_TRACE_FILE"] = str(trace)
                C, perf = t._run_gemm_on_sim(M, N, K, sched, A, W, Path(td))
                events = [json.loads(l) for l in trace.read_text().splitlines()]
                reg = json.loads((Path(td) / f"{sched}_{M}x{N}x{K}" / "regions.json").read_text())
                wins = _windows(events, reg)
                key = f"{M}x{N}x{K}/{sched}"
                per_sid = {}
                # Group by tile role (A / W / C / zero row) and pad; the very first DMA of
                # the kernel (prologue) is excluded from the steady-state statistics.
                for grp in sorted({(w["role"], w["sid"]) for w in wins}):
                    ws = [w for w in wins if (w["role"], w["sid"]) == grp and not w["first"]]
                    if not ws:
                        continue
                    per_sid[f"{grp[0]}@sp{grp[1]}"] = {
                        "dma_loads": len(ws),
                        "pkts_min": min(w["pkts"] for w in ws),
                        "pkts_mean": round(statistics.mean(w["pkts"] for w in ws), 1),
                        "gemm_between_mean": round(statistics.mean(w["gemm"] for w in ws), 1),
                        "lwvi_between_mean": round(statistics.mean(w["lwvi"] for w in ws), 1),
                    }
                result[key] = {
                    "per_sid": per_sid,
                    "packets_executed": perf.get("packets_executed"),
                    "bytes_loaded": perf.get("bytes_loaded"),
                    "bytes_stored": perf.get("bytes_stored"),
                    "C_sha_u32": int(np.bitwise_xor.reduce(C.view(np.uint32).ravel())),
                }
                print(key, json.dumps(per_sid))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
