#!/usr/bin/env python3
"""Summarise cycle_sim/run_matrix.sh output: cycles per (program, opt, config),
deltas vs the baseline schedule, and output checks against ref.npy (A @ W in
numpy, fp32 accumulate of BF16 inputs) with NO column flip.

usage: python cycle_sim/analyze_matrix.py <programs dir>   (numpy only)
Writes <programs dir>/summary.json and summary.md.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np


def cos(a, b):
    a = a.astype(np.float64).ravel(); b = b.astype(np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else float("nan")


def bits(x):
    return (np.asarray(x, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def main():
    root = Path(sys.argv[1])
    rows = []
    for d in sorted(p for p in root.iterdir() if (p / "gemm.c").exists()):
        lay = json.loads((d / "layout.json").read_text())
        ref = np.load(d / "ref.npy")
        for run in sorted(d.glob("O*/*/perf.json")):
            rd = run.parent
            perf = json.loads(run.read_text())
            log = (rd / "run.log").read_text()
            cy = np.load(rd / "C_cycle.npy").astype(np.float32)
            mast = perf["memory"]["masters"]
            g = re.search(r"against the functional sim.*?\n((?:  .*\n)+)", log)
            gold = None
            if g:
                gl = g.group(1)
                gold = dict(
                    register_writes_match="every register write matches" in gl,
                    final_state_differences=int(m.group(1)) if (m := re.search(r"(\d+) differences", gl)) else 0,
                    dram_diff_addr_range=(lambda a: [min(a), max(a)] if a else None)(
                        re.findall(r"DRAM (0x[0-9a-f]+):", gl)))
            dep = re.search(r"dependency check: (.*)", log)
            c = cos(cy, ref)
            rows.append(dict(
                program=d.name, shape=f"{lay['M']}x{lay['N']}x{lay['K']}", schedule=lay["schedule"],
                opt=rd.parent.name, config=rd.name, machine=re.search(r"machine: (.*)", log).group(1),
                rc=json.loads((rd / "run_status.json").read_text())["rc"],
                cycles=perf["cycles"], packets=perf["issue"]["packets"], ops=perf["issue"]["ops"],
                lw_vi=perf["instruction_mix"].get("weight_load", 0),
                gemm_ops=perf["instruction_mix"].get("gemm", 0),
                sdma_load=perf["instruction_mix"].get("sdma_load", 0),
                sdma_store=perf["instruction_mix"].get("sdma_store", 0),
                dram_scpad_bytes=sum(mast[k]["bytes"] for k in mast if k.startswith("scpad")),
                dram_icache_bytes=mast["icache"]["bytes"], dram_dcache_bytes=mast["dcache"]["bytes"],
                model_bytes=lay["traffic_model"]["bytes_loaded"] + lay["traffic_model"]["bytes_written"],
                cycle_breakdown=perf["cycle_breakdown"],
                cos_vs_numpy=c, maxabs_vs_numpy=float(np.abs(cy - ref).max()),
                output_correct=bool(c == c and c >= 0.9999),
                out_bits_sha=__import__("hashlib").sha256(bits(cy).tobytes()).hexdigest()[:16],
                dependency_check=dep.group(1) if dep else None, golden=gold))
    base = {(r["shape"], r["opt"], r["config"]): r for r in rows if r["schedule"] == "baseline"}
    for r in rows:
        b = base.get((r["shape"], r["opt"], r["config"]))
        ok = b and b["output_correct"] and r["output_correct"]
        r["delta_vs_baseline_pct"] = round(100 * (r["cycles"] / b["cycles"] - 1), 2) if ok else None
    (root / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")
    L = ["| shape (MxNxK) | schedule | opt | config | cycles | delta vs baseline | packets | lw.vi | SDMA ld/st | "
         "DRAM B scpad / icache / dcache | cos vs numpy (no flip) | max abs err | correct |",
         "|---|---|---|---|---:|---:|---:|---:|---|---|---:|---:|---|"]
    for r in sorted(rows, key=lambda r: (r["opt"], r["config"], r["shape"], r["schedule"])):
        dl = "" if r["schedule"] == "baseline" else (
            "n/a" if r["delta_vs_baseline_pct"] is None else f"{r['delta_vs_baseline_pct']:+.1f}%")
        L.append(f"| {r['shape']} | {r['schedule']} | {r['opt']} | {r['config']} | {r['cycles']:,} | {dl} | "
                 f"{r['packets']:,} | {r['lw_vi']} | {r['sdma_load']}/{r['sdma_store']} | "
                 f"{r['dram_scpad_bytes']:,} / {r['dram_icache_bytes']:,} / {r['dram_dcache_bytes']:,} | "
                 f"{r['cos_vs_numpy']:.7f} | {r['maxabs_vs_numpy']:.4f} | {'yes' if r['output_correct'] else 'NO'} |")
    (root / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
