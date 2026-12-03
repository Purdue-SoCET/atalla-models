#!/usr/bin/env python3
"""Where do the legal packetizer's extra packets come from?

Runs each model through run_graph.py (validate, chained, seed 42) under a ladder
of packetizer variants and records static rows, stall rows, dynamic packets and
retired instructions.  The what-if variants patch the compiler packetizer's rule
tables IN THIS PROCESS ONLY (nothing on disk changes); their images break the
packet rules on purpose, which the audit reports, so they are counterfactuals
for attribution, not candidates.

  compiler          default: compiler packetizer, stall rows kept       (legal)
  compact           compiler packets, all-NOP stall rows dropped         (legal)
  compact+nofu      ... and no "one instruction per scalar unit" rule    (ILLEGAL what-if)
  compact+noports   ... and no register-file read-port limit             (ILLEGAL what-if)
  compact+nofu+noports                                                   (ILLEGAL what-if)
  legacy            functional_sim schedule_program                      (illegal)

usage: python inflation_ablation.py <out-dir> [model ...]
Env: ATALLA_COMPILER_PATH / ATALLA_SIM_PATH as for run_graph.py.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
GRAPH = REPO / "atalla-graph"
MODELS = ["basic", "layernorm_smoke", "alexnet_small", "vit_micro", "gpt2_mlp", "gpt2_attn", "gpt2_block"]
VARIANTS = [  # name, ATALLA_PACKETIZER, patches
    ("compiler", "compiler", ""),
    ("compact", "compiler-compact", ""),
    ("compact+nofu", "compiler-compact", "nofu"),
    ("compact+noports", "compiler-compact", "noports"),
    ("compact+nofu+noports", "compiler-compact", "nofu,noports"),
    ("legacy", "legacy", ""),
]

_CHILD = r"""
import os, sys
patches = set(filter(None, sys.argv.pop(1).split(",")))
import run_graph
from codegen import packet_legality as pl
if patches:
    pl.use_in_tree_ppci()
    from ppci.arch.atalla import packetizer as pk
    if "nofu" in patches:
        pk.SCALAR_FUS = set()
    if "noports" in patches:
        for k in pk.READ_PORT_LIMITS:
            pk.READ_PORT_LIMITS[k] = 10 ** 6
run_graph.main()
"""


def run(model: str, name: str, packetizer: str, patches: str, out: Path) -> dict:
    d = out / model / name.replace("+", "_")
    d.mkdir(parents=True, exist_ok=True)
    mj = d / "metrics.json"
    env = {**os.environ, "ATALLA_PACKETIZER": packetizer}
    env["PYTHONPATH"] = str(Path(env.get("ATALLA_COMPILER_PATH") or REPO / "aihw-ppci-compiler"))
    cmd = [sys.executable, "-c", _CHILD, patches, "--model", model, "--mode", "validate", "--seed", "42",
           "--quiet", "--relaxed-end", "--out-dir", str(d / "out"), "--metrics-json", str(mj)]
    if model == "alexnet_small":
        cmd += ["--scale", "0.01"]
    res = subprocess.run(cmd, cwd=str(GRAPH), env=env, capture_output=True, text=True)
    (d / "run.log").write_text(res.stdout + res.stderr)
    m = json.loads(mj.read_text())
    a, leg = m["aggregate_metrics"], m["packet_legality"]
    return {
        "model": model, "variant": name, "returncode": res.returncode,
        "final_cosine": (m.get("end_to_end") or {}).get("cos_sim"),
        "sched_packets": a["total_sched_packets"], "stall_rows": a["sched_packets_empty"],
        "dyn_packets": a["total_emu_packets"], "retired": a["total_emu_instructions_retired"],
        "violating_rows": leg["violating_rows"], "per_rule": leg["per_rule"],
        "rtl_legal": leg["rtl_legal"],
    }


def main():
    out = Path(sys.argv[1]).resolve()
    models = sys.argv[2:] or MODELS
    rows = []
    for model in models:
        for name, packetizer, patches in VARIANTS:
            r = run(model, name, packetizer, patches, out)
            rows.append(r)
            print(json.dumps(r), flush=True)
    (out / "inflation_ablation.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
