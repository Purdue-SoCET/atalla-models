#!/usr/bin/env python3
"""GEMM shape census: every GEMM the graph compiler emits, per model, and what it is.

Static part (no simulator run): builds each model's planned FX graph with
``run_graph.build_graph`` (trace, lower Linear, shape propagation, ``plan_tiles``)
and lists every node whose kernel is the tiled GEMM (``conv`` after im2col,
``linear``, ``matmul``) with M, N, K, the tile counts ``gemm.py`` loops over, a
role label taken from the graph (which weight, or which attention product), the
schedule ``ATALLA_GEMM_SCHEDULE=auto`` resolves to, and ``gemm_traffic``.
Fused attention nodes (``atalla_sdpa``) are listed too: they do not go through
``gemm.py`` but contain the QK^T and PV products.

Dynamic part (``--runs DIR``): joins each node with ``layers.csv`` of a
``bench/run_benchmark.py`` run directory ``DIR/<model>__<tag>__<stamp>/``
(functional sim, default packetizer and schedule) to get dynamic packets and
the simulator's matmul FLOP count, and the share of the model's totals.

ELF part (``--inference DIR``): GEMM-class kernel calls of the atalla-inference
ELF models, read from ``raw/sb_schedule_calls.json``, ``raw/tensor_manifest.json``
and ``layers.csv`` of the committed runs in ``docs/baselines-inference-2026-11-29``.
Those calls run atalla-kernels' own conv / matmul kernels, not ``gemm.py``; the
shape is the logical GEMM they compute.

usage (atalla-models venv; ATALLA_SIM_PATH / ATALLA_COMPILER_PATH as usual):
  python cycle_sim/gemm_census.py --runs <census runs dir> \
      --inference docs/baselines-inference-2026-11-29 --out cycle_runs/sim_a7f2209_shapes
Writes <out>/census.json and <out>/census.md.
"""
import argparse
import csv
import json
import math
import sys
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRAPH = ROOT / "atalla-graph"
TILE = 32

# model, scale (alexnet only), label, run tag used by --runs
CONFIGS = [
    ("basic", None, "basic", "census"),
    ("layernorm_smoke", None, "layernorm_smoke", "census"),
    ("alexnet_small", 0.01, "alexnet_small@0.01", "census-s0.01"),
    ("alexnet_small", 0.125, "alexnet_small@0.125", "census-s0.125"),
    ("vit_micro", None, "vit_micro", "census"),
    ("gpt2_mlp", None, "gpt2_mlp", "census"),
    ("gpt2_attn", None, "gpt2_attn", "census"),
    ("gpt2_block", None, "gpt2_block", "census"),
]


def _src(node):
    """Follow layout-only nodes (transpose etc.) back to the producing node."""
    seen = []
    n = node
    while hasattr(n, "op") and n.op in ("call_method", "call_function") and \
            n.meta.get("atalla_op") in ("transpose", "permute", "contiguous", "flatten", "detach", "expand"):
        seen.append(n.meta.get("atalla_op"))
        n = n.args[0]
    return n, seen


def role_of(node, kind):
    if kind == "conv":
        p = node.meta["tile_config"].params
        return f"conv as GEMM (im2col {p['R']}x{p['S']}, Cin {p['C_in']} -> Cout {p['N']}, out {p['Ho']}x{p['Wo']})"
    if kind == "linear":
        return f"linear {node.target}"
    rhs, via = _src(node.args[1])
    if getattr(rhs, "op", None) == "get_attr":
        name = str(rhs.target)
        return f"linear weight {name}" if name.endswith("weight") else f"matmul with parameter {name}"
    if "transpose" in via:
        return f"attention scores Q K^T (rhs = transpose of {rhs.name})"
    return f"attention P V (rhs = activation {rhs.name})"


def static_census():
    sys.path.append(str(GRAPH))          # after functional_sim (bare `kernels` stays the sim's)
    import torch
    import run_graph
    from graph.fx_capture import get_node_shape
    gk = sys.modules["_atalla_emit_kernels.gemm"] if "_atalla_emit_kernels.gemm" in sys.modules else None
    if gk is None:
        from codegen import c_emitter  # noqa: F401  (registers _atalla_emit_kernels)
        import importlib
        gk = importlib.import_module("_atalla_emit_kernels.gemm")
    out = OrderedDict()
    for model, scale, label, tag in CONFIGS:
        torch.manual_seed(42)
        m, x, _ = run_graph.load_model(model, scale if scale is not None else 0.01)
        gm = run_graph.build_graph(m, x, verbose=False)
        rows = []
        for node in gm.graph.nodes:
            tc = node.meta.get("tile_config")
            if tc is None:
                continue
            kt = tc.kernel_type
            p = tc.params
            if kt in ("conv", "linear", "matmul"):
                M, N, K = int(p["M"]), int(p["N"]), int(p["K"])
                auto = gk.auto_schedule(M, N, K)
                rows.append(dict(
                    node=node.name, kernel=kt, M=M, N=N, K=K,
                    M_tiles=math.ceil(M / TILE), N_tiles=math.ceil(N / TILE), K_tiles=math.ceil(K / TILE),
                    tile_steps=math.ceil(M / TILE) * math.ceil(N / TILE) * math.ceil(K / TILE),
                    role=role_of(node, kt), auto=auto, flops_logical=2 * M * N * K,
                    out_shape=list(get_node_shape(node) or []),
                    traffic={s: gk.gemm_traffic(M, N, K, s) for s in ("baseline", "double_buffer", "weight_stationary")}))
            elif kt == "atalla_sdpa":
                rows.append(dict(
                    node=node.name, kernel="atalla_sdpa", fused=True,
                    N_tokens=int(p.get("N", 0)), D=int(p.get("D", 0)), use_flash=bool(p.get("use_flash", False)),
                    role="fused attention (QK^T, softmax, PV); kernels/flash_sdpa_n32d32.c when ATALLA_SDPA_FLASH=1, "
                         "else BF16 NumPy reference; not a gemm.py program"))
        out[label] = dict(model=model, scale=scale, tag=tag, gemm=rows)
    return out


def join_runs(census, runs_dir):
    runs_dir = Path(runs_dir)
    for label, c in census.items():
        cand = sorted(runs_dir.glob(f"{c['model']}__{c['tag']}__*"))
        if not cand:
            c["run"] = None
            continue
        rd = cand[-1]
        layers = list(csv.DictReader(open(rd / "layers.csv")))
        summ = json.loads((rd / "summary.json").read_text())
        by = {r["name"]: r for r in layers}
        tot_pk = sum(int(float(r["packets_executed"] or 0)) for r in layers)
        gem = [r for r in c["gemm"] if not r.get("fused")]
        for r in gem:
            L = by[r["node"]]
            assert (int(L["map_M"]), int(L["map_N"]), int(L["map_K"])) == (r["M"], r["N"], r["K"]), (label, r["node"])
            r["dyn_packets"] = int(float(L["packets_executed"]))
            r["flops_matmul_sim"] = int(float(L["flops_matmul"]))
            r["bytes_loaded"] = int(float(L["bytes_loaded"]))
            r["bytes_written"] = int(float(L["bytes_written"]))
        gp = sum(r["dyn_packets"] for r in gem)
        gf = sum(r["flops_logical"] for r in gem)
        for r in gem:
            r["share_model_dyn_packets"] = r["dyn_packets"] / tot_pk
            r["share_gemm_dyn_packets"] = r["dyn_packets"] / gp
            r["share_gemm_flops_logical"] = r["flops_logical"] / gf
        c["run"] = dict(run_id=rd.name, dyn_packets_total=tot_pk, gemm_dyn_packets=gp,
                        gemm_share_of_dyn_packets=gp / tot_pk, gemm_flops_logical=gf,
                        final_cosine=summ.get("final_cosine"), strict_pass=summ.get("strict_pass"),
                        packetizer="legacy (branch default)", schedule="baseline (branch default)",
                        provenance={k: (summ.get("provenance") or {}).get(k) for k in
                                    ("atalla_models_sha", "compiler_sha", "functional_sim_sha", "seed", "scale")})


def elf_census(inf_dir):
    out = OrderedDict()
    for rd in sorted(Path(inf_dir).glob("*__*__*")):
        if not (rd / "raw" / "sb_schedule_calls.json").exists():
            continue
        calls = json.loads((rd / "raw" / "sb_schedule_calls.json").read_text())
        tens = json.loads((rd / "raw" / "tensor_manifest.json").read_text())
        layers = {int(r["call_index"]): r for r in csv.DictReader(open(rd / "layers.csv"))}
        total = sum(int(r["cycles"]) for r in layers.values())
        rows = []
        for c in calls:
            t = c["tensors"]
            if c["abi_symbol"] == "conv_kernel":
                w = tens[t[1]]["shape"]            # (Cout, Cin, R, S)
                o = tens[t[-1]]["shape"]           # (1, Cout, Ho, Wo)
                M, N, K = o[2] * o[3], w[0], w[1] * w[2] * w[3]
                role = f"conv_kernel (conv_2d_nchw_fchw.c) {w[2]}x{w[3]}, Cin {w[1]} -> Cout {w[0]}, out {o[2]}x{o[3]}"
            elif c["abi_symbol"] == "matmul_kernel":
                a, w = tens[t[0]]["shape"], tens[t[1]]["shape"]
                M, K, N = (a[-2] if len(a) >= 2 else 1), a[-1], w[-1]
                role = f"matmul_kernel, rhs {t[1]}"
            else:
                continue
            L = layers[c["index"]]
            rows.append(dict(call_index=c["index"], node=t[-1], abi_symbol=c["abi_symbol"], M=M, N=N, K=K,
                             M_tiles=math.ceil(M / TILE), N_tiles=math.ceil(N / TILE), K_tiles=math.ceil(K / TILE),
                             role=role, flops_logical=2 * M * N * K, cycles=int(L["cycles"]),
                             cycle_share=float(L["cycle_share"]), dyn_packets=int(L["dyn_packets"])))
        out[rd.name] = dict(run_id=rd.name, layer_cycles_total=total, gemm=rows)
    return out


def pct(x):
    return f"{100 * x:.1f}%"


def write_md(census, elf, path):
    L = ["# GEMM shape census", "",
         "Generated by `cycle_sim/gemm_census.py`. One row per GEMM program the graph compiler emits",
         "(validate mode: one program per FX node). `tiles` = M_tiles x N_tiles x K_tiles of 32;",
         "`FLOPs` = 2*M*N*K (logical); `sim FLOPs` = functional-sim matmul counter (counts whole 32x32 tiles);",
         "`dyn pkts` = functional-sim dynamic packets of that node's program (legacy packetizer, baseline schedule).", ""]
    for label, c in census.items():
        run = c.get("run")
        L.append(f"## {label}")
        if run:
            L.append(f"run `{run['run_id']}`: {run['dyn_packets_total']:,} dynamic packets in total, "
                     f"{run['gemm_dyn_packets']:,} ({pct(run['gemm_share_of_dyn_packets'])}) in GEMM programs; "
                     f"final cosine {run['final_cosine']:.7f}")
        L += ["", "| node | M x N x K | tiles | role | auto picks | FLOPs | share of GEMM FLOPs | sim FLOPs | dyn pkts | "
              "share of GEMM pkts | share of model pkts |", "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
        for r in c["gemm"]:
            if r.get("fused"):
                L.append(f"| {r['node']} | (fused, N={r['N_tokens']} D={r['D']}) | | {r['role']} | n/a | | | | | | |")
                continue
            dyn = (f"{r['flops_matmul_sim']:,} | {r['dyn_packets']:,} | {pct(r['share_gemm_dyn_packets'])} | "
                   f"{pct(r['share_model_dyn_packets'])}") if "dyn_packets" in r else " | | | "
            share_f = pct(r["share_gemm_flops_logical"]) if "share_gemm_flops_logical" in r else ""
            L.append(f"| {r['node']} | {r['M']}x{r['N']}x{r['K']} | {r['M_tiles']}x{r['N_tiles']}x{r['K_tiles']} | "
                     f"{r['role']} | {r['auto']} | {r['flops_logical']:,} | {share_f} | {dyn} |")
        L.append("")
    if elf:
        L += ["## atalla-inference ELF models", "",
              "Logical GEMM shape of each conv / matmul kernel call. These run atalla-kernels' kernels at -O2 inside one",
              "linked ELF, not `gemm.py`, so `ATALLA_GEMM_SCHEDULE` does not apply to them; cycles are atalla-sim's,",
              "attributed per call by the harness (`docs/inference_stack_benchmarks.md`).", ""]
        for name, e in elf.items():
            L += [f"### {name}", "", "| call | node | M x N x K | tiles | kernel | FLOPs | cycles | share of model cycles |",
                  "|---:|---|---|---|---|---:|---:|---:|"]
            for r in e["gemm"]:
                L.append(f"| {r['call_index']} | {r['node']} | {r['M']}x{r['N']}x{r['K']} | "
                         f"{r['M_tiles']}x{r['N_tiles']}x{r['K_tiles']} | {r['role']} | {r['flops_logical']:,} | "
                         f"{r['cycles']:,} | {pct(r['cycle_share'])} |")
            L.append("")
    # distinct shapes
    shapes = OrderedDict()
    for label, c in census.items():
        for r in c["gemm"]:
            if r.get("fused"):
                continue
            s = shapes.setdefault((r["M"], r["N"], r["K"]), dict(auto=r["auto"], where=OrderedDict()))
            s["where"].setdefault(label, []).append(r["node"])
    for name, e in (elf or {}).items():
        for r in e["gemm"]:
            s = shapes.setdefault((r["M"], r["N"], r["K"]), dict(auto=None, where=OrderedDict()))
            s["where"].setdefault("ELF " + name.split("__20")[0], []).append(r["node"])
    L += ["## Distinct shapes", "", "| M x N x K | tiles | calls | appears in |", "|---|---|---:|---|"]
    for (M, N, K), s in sorted(shapes.items(), key=lambda kv: (-kv[0][0] * kv[0][1] * kv[0][2], kv[0])):
        where = "; ".join(f"{m}: {', '.join(n)}" for m, n in s["where"].items())
        calls = sum(len(n) for n in s["where"].values())
        L.append(f"| {M}x{N}x{K} | {math.ceil(M / TILE)}x{math.ceil(N / TILE)}x{math.ceil(K / TILE)} | {calls} | {where} |")
    Path(path).write_text("\n".join(L) + "\n")
    return shapes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs")
    ap.add_argument("--inference")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    census = static_census()
    if a.runs:
        join_runs(census, a.runs)
    elf = elf_census(a.inference) if a.inference else {}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    shapes = write_md(census, elf, out / "census.md")
    (out / "census.json").write_text(json.dumps(dict(
        graph_models=census, elf_models=elf,
        distinct_shapes=[dict(M=k[0], N=k[1], K=k[2], auto=v["auto"], where=v["where"]) for k, v in shapes.items()]),
        indent=1) + "\n")
    print((out / "census.md").read_text())


if __name__ == "__main__":
    main()
