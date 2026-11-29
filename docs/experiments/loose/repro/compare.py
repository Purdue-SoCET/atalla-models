import json,sys
pairs=[("base/docs/baselines/basic__strict-chained__20261104-1458/summary.json","repro/basic__repro-strict-chained__20261117-0118/summary.json"),
("base/docs/baselines/gpt2_block__sched-baseline__20261104-1558/summary.json","repro/gpt2_block__repro-sched-baseline__20261117-0119/summary.json")]
keys=["final_cosine","rel_l2","bytes_loaded","bytes_written","dyn_packets","sched_packets","retired_instructions","flops","emulated_layer_count"]
for a,b in pairs:
    A=json.load(open(a));B=json.load(open(b))
    print(A["run_id"],"vs",B["run_id"])
    for k in keys: print(f"  {k:22s} {A.get(k)!r:24} {B.get(k)!r:24} {'MATCH' if A.get(k)==B.get(k) else 'DIFF'}")
    la,lb=A["layers"],B["layers"]
    diffs=[(x["node"],f) for x,y in zip(la,lb) for f in ("cos_sim","sched_packets","dyn_packets") if x.get(f)!=y.get(f)]
    print("  layers",len(la),len(lb),"per-layer diffs:",diffs[:10])
