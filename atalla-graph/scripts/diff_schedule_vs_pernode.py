#!/usr/bin/env python3
"""Diff single-program schedule results against per-node chained validate, node by node.

For one model/seed this runs (1) per-node chained validate and (2) the whole-program
schedule in the functional simulator, then reports for every scheduled node:

  * whether the two simulator results are bit-identical (a stale scratchpad, DRAM overlap
    or wrong tile in the single program would show up here as a mismatch),
  * the error of each against the traced BF16 PyTorch reference,
  * for ReLU nodes, whether the output equals max(0, simulator input) exactly, and
    how many elements survive (sparse survivors make *relative* error blow up).

Usage (from atalla-graph/):
    python scripts/diff_schedule_vs_pernode.py --model alexnet_small --scale 0.01 --seed 42
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.generate_schedule import write as write_schedule  # noqa: E402
from run_graph import (  # noqa: E402
    _layer_compare_metrics, build_graph, load_model, run_validate, verify_schedule,
)


def bf16_ulp(x: float) -> float:
    """Spacing of BF16 (8-bit significand) at magnitude |x|."""
    if x == 0:
        return 0.0
    return float(2.0 ** (np.floor(np.log2(abs(x))) - 7))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="alexnet_small")
    ap.add_argument("--scale", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--json", default=None, help="write the per-node table to this path")
    args = ap.parse_args()

    out_dir = Path(args.out_dir or tempfile.mkdtemp(prefix="sched_diff_"))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model, x, _ = load_model(args.model, args.scale)

    import copy
    fp32_model = copy.deepcopy(model).float().eval()

    gm = build_graph(model, x, verbose=False)
    per_node = run_validate(gm, model, x, str(out_dir / "pernode"), verbose=False)["activations"]

    gm_s = copy.deepcopy(gm)
    placeholder = next(n for n in gm_s.graph.nodes if n.op == "placeholder")
    schedule = write_schedule(gm_s, str(out_dir / "schedule"), {placeholder.target: x.bfloat16().clone()})
    report = verify_schedule(schedule, gm_s, x, str(out_dir / "schedule"), verbose=False)
    npz = np.load(out_dir / "schedule" / "schedule_outputs.npz")

    # FP32 reference of the same weights (BF16-rounded weights, FP32 arithmetic): how far the
    # BF16 PyTorch reference itself sits from exact arithmetic at each node.
    fp32 = {}
    gm_fp32 = copy.deepcopy(gm).float()

    class Rec(torch.fx.Interpreter):
        def run_node(self, n):
            r = super().run_node(n)
            if isinstance(r, torch.Tensor):
                fp32[n.name] = r.detach().float().numpy().copy()
            return r

    with torch.no_grad():
        Rec(gm_fp32).run(x.bfloat16().float())

    rows = []
    nodes = {n.name: n for n in gm.graph.nodes}
    print(f"model={args.model} scale={args.scale} seed={args.seed}")
    print(f"{'node':12s} {'op':8s} {'bit-identical':13s} {'rel_l2 sched':>12s} {'rel_l2 pernode':>14s} "
          f"{'max_abs':>10s} {'ref_norm':>9s} {'nz/elems':>9s} {'ref-vs-fp32':>11s}")
    for kernel in schedule.manifest["kernels"]:
        name = kernel["node"]
        if f"result_{name}" not in npz.files:
            continue
        sched = npz[f"result_{name}"].astype(np.float32)
        ref = npz[f"reference_{name}"].astype(np.float32)
        pn = np.asarray(per_node[name], dtype=np.float32).reshape(sched.shape)
        same = bool(np.array_equal(sched, pn))
        ms = _layer_compare_metrics(ref, sched)
        mp = _layer_compare_metrics(ref, pn)
        row = {
            "node": name, "op": kernel["operation"], "bit_identical": same,
            "max_abs_sched_vs_pernode": float(np.max(np.abs(sched - pn))),
            "rel_l2_schedule": ms["rel_l2_error"], "rel_l2_pernode": mp["rel_l2_error"],
            "relmax_schedule": ms["rel_max_abs_error"], "cos_schedule": ms["cos_sim"],
            "max_abs_error": ms["max_abs_error"], "rmse": ms["rmse"],
            "ref_norm": float(np.linalg.norm(ref)), "elems": int(ref.size),
            "ref_nonzero": int(np.count_nonzero(ref)),
        }
        if name in fp32 and fp32[name].shape == ref.shape:
            row["rel_l2_bf16ref_vs_fp32"] = _layer_compare_metrics(fp32[name], ref)["rel_l2_error"]
        if kernel["operation"] == "relu":
            src = nodes[name].args[0].name
            if f"result_{src}" in npz.files:
                src_s, src_r = npz[f"result_{src}"], npz[f"reference_{src}"]
                row["relu_exact_on_sim_input"] = bool(np.array_equal(np.maximum(src_s, 0), sched))
                row["input_rel_l2"] = _layer_compare_metrics(src_r, src_s)["rel_l2_error"]
                row["input_ref_norm"] = float(np.linalg.norm(src_r))
                row["input_abs_err_l2"] = float(np.linalg.norm(src_s - src_r))
                row["output_abs_err_l2"] = float(np.linalg.norm(sched - ref))
                keep = ref > 0
                if keep.any():
                    row["surviving_mean_abs_ref"] = float(np.mean(np.abs(ref[keep])))
                    row["input_bf16_ulp_at_max"] = bf16_ulp(float(np.max(np.abs(src_r))))
                    row["max_abs_error_in_input_ulps"] = (
                        ms["max_abs_error"] / row["input_bf16_ulp_at_max"])
        rows.append(row)
        print(f"{name:12s} {row['op']:8s} {str(same):13s} {row['rel_l2_schedule']:12.6g} "
              f"{row['rel_l2_pernode']:14.6g} {row['max_abs_error']:10.4g} {row['ref_norm']:9.4f} "
              f"{row['ref_nonzero']:4d}/{row['elems']:<4d} "
              f"{row.get('rel_l2_bf16ref_vs_fp32', float('nan')):11.4g}")

    mismatched = [r["node"] for r in rows if not r["bit_identical"]]
    print(f"\nnodes compared: {len(rows)}; bit-identical schedule vs per-node: "
          f"{len(rows) - len(mismatched)}; mismatched: {mismatched or 'none'}")
    for r in rows:
        if "relu_exact_on_sim_input" in r:
            print(f"  {r['node']}: relu==max(0, sim input) exactly: {r['relu_exact_on_sim_input']}; "
                  f"input |err|_2={r['input_abs_err_l2']:.4g} on |ref|_2={r['input_ref_norm']:.4g} "
                  f"(rel {r['input_rel_l2']:.4g}) -> output |err|_2={r['output_abs_err_l2']:.4g} on "
                  f"|ref|_2={r['ref_norm']:.4g} (rel {r['rel_l2_schedule']:.4g}); "
                  f"max_abs = {r.get('max_abs_error_in_input_ulps', float('nan')):.2f} BF16 ulp of the input range")
    print(f"schedule verify (all nodes strict): {'PASS' if report['passed'] else 'FAIL'}")
    if args.json:
        Path(args.json).write_text(json.dumps({"model": args.model, "scale": args.scale,
                                               "seed": args.seed, "rows": rows}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
