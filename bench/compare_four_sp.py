#!/usr/bin/env python3
"""Tabulate the four_sp harness matrix (runs/) and check SP0/SP1 bit-identity of the
modified functional_sim against committed baselines (docs/baselines/*sched-*).
Reads only on-disk summary.json / layers.csv / *_perf.out. No simulation."""
import csv, glob, json, os, re, sys
WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(WT, "runs"); BASE = os.path.join(WT, "docs", "baselines")
MODELS = ["basic", "gpt2_attn", "gpt2_block", "alexnet_small"]
SCHEDS = ["baseline", "double_buffer", "four_sp"]
KEYS = ["final_cosine", "rel_l2", "bytes_loaded", "bytes_written", "dyn_retired_sdma",
        "dyn_packets", "sched_packets", "retired_instructions", "flops"]

def one(pat):
    m = sorted(glob.glob(pat)); return m[-1] if m else None

def summ(d): return json.load(open(os.path.join(d, "summary.json")))

def perf_sum(d, key):
    tot = 0
    for f in glob.glob(os.path.join(d, "out", "*_perf.out")):
        for line in open(f):
            m = re.match(rf"\s*{key}\s*[:=]\s*([0-9.]+)", line)
            if m: tot += float(m.group(1))
    return int(tot)

def layers(d):
    with open(os.path.join(d, "layers.csv")) as fh:
        return [{k: r[k] for k in ("name", "cos_sim", "packets_executed", "sched_packets",
                                   "bytes_loaded", "bytes_written", "max_abs_error")} for r in csv.DictReader(fh)]

out = {"matrix": {}, "identity_vs_committed": {}}
print("| model | schedule | run | rc | cosine | bytes L | bytes W | SP2 L | SDMA ops | dyn pkts | sched pkts | retired |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for m in MODELS:
    for s in SCHEDS:
        d = one(os.path.join(RUNS, f"{m}__4sp-{s}__*"))
        S = summ(d)
        sp2 = perf_sum(d, "bytes_loaded_sp2"); sp3 = perf_sum(d, "bytes_loaded_sp3")
        row = {k: S.get(k) for k in KEYS}; row.update(run=os.path.basename(d), rc=S["run_returncode"],
                                                       bytes_loaded_sp2=sp2, bytes_loaded_sp3=sp3)
        out["matrix"][f"{m}/{s}"] = row
        print(f"| {m} | {s} | {row['run']} | {row['rc']} | {row['final_cosine']} | {row['bytes_loaded']} | "
              f"{row['bytes_written']} | {sp2} | {row['dyn_retired_sdma']} | {row['dyn_packets']} | "
              f"{row['sched_packets']} | {row['retired_instructions']} |")

print("\nfour_sp vs baseline / double_buffer: final cosine and per-layer cos_sim / max_abs_error equal?")
for m in MODELS:
    L = {s: layers(one(os.path.join(RUNS, f"{m}__4sp-{s}__*"))) for s in SCHEDS}
    for ref in ("baseline", "double_buffer"):
        same = [(a["cos_sim"], a["max_abs_error"]) == (b["cos_sim"], b["max_abs_error"]) for a, b in zip(L["four_sp"], L[ref])]
        out.setdefault("four_sp_accuracy_equal", {})[f"{m}/four_sp_vs_{ref}"] = {
            "layers": len(same), "layers_equal": sum(same),
            "final_cosine_equal": out["matrix"][f"{m}/four_sp"]["final_cosine"] == out["matrix"][f"{m}/{ref}"]["final_cosine"]}
        print(f"  {m} four_sp vs {ref}: {sum(same)}/{len(same)} layers equal (cos_sim,max_abs_error); "
              f"final cosine equal={out['four_sp_accuracy_equal'][f'{m}/four_sp_vs_{ref}']['final_cosine_equal']}")

print("\nModified sim (SP2/SP3) vs committed baselines on stock sim f159f0d:")
for m in MODELS:
    for s in ("baseline", "double_buffer"):
        c = one(os.path.join(BASE, f"{m}__sched-{s}__*"))
        r = one(os.path.join(RUNS, f"{m}__4sp-{s}__*"))
        if not c: print(f"  {m}/{s}: no committed baseline"); continue
        A, B = summ(c), summ(r)
        diff = {k: (A.get(k), B.get(k)) for k in KEYS if A.get(k) != B.get(k)}
        ld = layers(c) == layers(r)
        out["identity_vs_committed"][f"{m}/{s}"] = {"committed": os.path.relpath(c, WT), "rerun": os.path.relpath(r, WT),
                                                     "summary_diffs": diff, "per_layer_identical": ld}
        print(f"  {m}/{s}: {os.path.basename(c)} vs {os.path.basename(r)} summary diffs={diff or 'none'} per-layer identical={ld}")
if len(sys.argv) > 1:
    json.dump(out, open(sys.argv[1], "w"), indent=1)
