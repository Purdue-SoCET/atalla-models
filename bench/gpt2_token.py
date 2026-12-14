#!/usr/bin/env python3
"""Packet cost of full-size GPT-2 (124M) on Atalla: decode and prefill.

Runs every kernel of one GPT-2 small forward pass at its real shape on the
Rust functional sim and adds them up:

    python bench/gpt2_token.py --tokens 1            # one decoded token, 32-token context
    python bench/gpt2_token.py --tokens 32           # 32-token prefill
    python bench/gpt2_token.py --tokens 1 --compiled # also the AtallaC kernels
    python bench/gpt2_token.py --tokens 32 --json out.json --keep DIR

Model: 12 layers, width 768, 12 heads of 64, MLP 3072, vocabulary 50257.
``--tokens M`` rows go through every layer against a context of ``--context``
keys and values per head (the KV cache for decode). Layers and heads have the
same shapes, so one of each kernel is simulated (random data) and multiplied.
Linear layers load their bias into C before the GEMM. Token and position
embedding lookup is a table read and is left out; the LM head runs for one
token. The causal mask add is only needed when M > 1.

Limits that shape the numbers: the softmax kernel takes rows of at most 32, so
the context is capped at 32; GELU uses the horner kernel.

Array use is useful multiply-accumulates over the capacity of the systolic
packets: each ``gemm.vv`` or ``lw.vi`` occupies the 32x32 array for a packet,
and a weight push does no arithmetic.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gemm_packed_check as gp  # noqa: E402
import packed_ops_check as po  # noqa: E402
from gemm_packed_check import RUST, ce  # noqa: E402
from packet_profile import gemm_floor_instructions, packet_floor  # noqa: E402

D, HEADS, DH, HID, VOCAB, LAYERS = 768, 12, 64, 3072, 50257, 12
BUCKETS = ("branch_control", "sdma", "scalar_alu", "vector_mem", "vector_alu", "gemm_systolic", "move_convert")


def perf(work: Path, tag: str) -> dict:
    out = {}
    for line in open(work / f"{tag}_perf.out"):
        k, _, v = line.partition(":")
        try:
            out[k.strip()] = float(v)
        except ValueError:
            pass
    return out


def plan(M: int, T: int) -> list[tuple]:
    """(name, kind, shape, count per forward pass, where)."""
    per_layer = [
        ("ln_1", "ln", (M, D), 1),
        ("c_attn (q, k, v)", "gemm", (M, 3 * D, D, True), 1),
        ("scores q.K^T", "gemm", (M, T, DH, False), HEADS),
        ("scale", "mul", (M * T,), HEADS),
        *([("causal mask", "add", (M * T,), HEADS)] if M > 1 else []),
        ("softmax", "sm", (M, T), HEADS),
        ("p.V", "gemm", (M, DH, T, False), HEADS),
        ("attn c_proj", "gemm", (M, D, D, True), 1),
        ("residual 1", "add", (M * D,), 1),
        ("ln_2", "ln", (M, D), 1),
        ("mlp c_fc", "gemm", (M, HID, D, True), 1),
        ("gelu", "gelu", (M * HID,), 1),
        ("mlp c_proj", "gemm", (M, D, HID, True), 1),
        ("residual 2", "add", (M * D,), 1),
    ]
    rows = [(n, k, s, c * LAYERS) for n, k, s, c in per_layer]
    rows += [("ln_f", "ln", (1, D), 1), ("lm_head", "gemm", (1, VOCAB, D, False), 1)]
    return rows


def build(kind: str, shape: tuple, seed: int):
    """Returns (DRAM image, packed asm, AtallaC source, useful MACs, gemm dims)."""
    rng = np.random.default_rng(seed)
    if kind == "gemm":
        M, N, K, bias = shape
        img, (a, w, c), _ = gp.build(M, N, K, bias, seed)
        asm = ce._ek.gemm_packed_asm(M, N, K, a, w, c, c_zero=not bias)[0]
        return img, asm, ce._gemm_c(M, N, K, "baseline"), M * N * K, (M, N, K)
    if kind in ("add", "mul"):
        img, c_src, asm, _, _ = po.eltwise_case(kind, shape[0], rng)
    elif kind == "ln":
        img, c_src, asm, _, _ = po.layernorm_case(shape[0], shape[1], rng)
    elif kind == "sm":
        img, c_src, asm, _, _ = po.softmax_case(shape[0], shape[1], rng)
    elif kind == "gelu":
        img, c_src, asm, _, _ = po.gelu_case("horner", shape[0], rng)
    else:
        raise ValueError(kind)
    return img, asm, c_src, 0, None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=int, default=1, help="rows through the model: 1 = decode, 32 = prefill")
    ap.add_argument("--context", type=int, default=32, help="keys/values per head (at most 32)")
    ap.add_argument("--compiled", action="store_true", help="also run the AtallaC (compiled) kernels")
    ap.add_argument("--skip-lm-head", action="store_true")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--keep", type=Path, help="keep the packed .in files here (for bench/cycle_check.py)")
    args = ap.parse_args()
    if not RUST.exists():
        print("build the Rust simulator first: (cd funcsim-rs && cargo build --release)", file=sys.stderr)
        return 2
    M, T = args.tokens, args.context
    rows, cache = [], {}
    with tempfile.TemporaryDirectory() as td:
        work = args.keep or Path(td)
        work.mkdir(parents=True, exist_ok=True)
        for i, (name, kind, shape, count) in enumerate(plan(M, T)):
            if args.skip_lm_head and name == "lm_head":
                continue
            key = (kind, shape)
            if key not in cache:
                tag = f"k{len(cache):02d}_{kind}_" + "x".join(str(int(s)) for s in shape)
                img, asm, c_src, macs, dims = build(kind, shape, i)
                data = img.render_data_mem(include_zeros=True)
                t0 = time.time()
                in_p = ce._bc.compile_prepacked_asm(asm)[0]
                gp.run(ce.render_testfile(in_p.split("\n.data")[0].strip(), data), work, tag)
                r = {"perf": perf(work, tag), "macs": macs, "sim_s": time.time() - t0, "tag": tag}
                r["floor"] = packet_floor(*gemm_floor_instructions(*dims)) if dims else None
                if args.compiled:
                    in_b = ce._bc.compile_asm(ce.compile_c(c_src, str(work), "base"))[0]
                    gp.run(ce.render_testfile(in_b.split("\n.data")[0].strip(), data), work, "base")
                    r["compiled"] = perf(work, "base")["packets_executed"]
                cache[key] = r
                print(f"  ran {tag}: {int(r['perf']['packets_executed'])} packets", file=sys.stderr, flush=True)
            r = cache[key]
            p = r["perf"]
            rows.append({
                "name": name, "kind": kind, "shape": list(shape), "count": count,
                "packets_each": int(p["packets_executed"]), "packets": int(p["packets_executed"]) * count,
                "floor": r["floor"] * count if r["floor"] else None,
                "compiled": int(r["compiled"]) * count if "compiled" in r else None,
                "macs": r["macs"] * count,
                "slots": int(p["packet_slots_executed_filled"]) * count,
                **{b: int(p.get(f"dyn_retired_{b}", 0)) * count for b in BUCKETS},
            })
    total = sum(r["packets"] for r in rows)
    print(f"\nGPT-2 small, {M} token(s) through {LAYERS} layers, context {T}")
    print(f"{'op':<18} {'shape':<16} {'x':>4} {'packets':>10} {'share':>6} {'compiled':>11} {'floor':>9}")
    for r in rows:
        shape = "x".join(str(s) for s in r["shape"][:3])
        print(f"{r['name']:<18} {shape:<16} {r['count']:>4} {r['packets']:>10} {100 * r['packets'] / total:>5.1f}% "
              f"{r['compiled'] if r['compiled'] is not None else '-':>11} {r['floor'] if r['floor'] else '-':>9}")
    by_kind: dict[str, int] = {}
    for r in rows:
        by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + r["packets"]
    slots = {b: sum(r[b] for r in rows) for b in BUCKETS}
    filled = sum(r["slots"] for r in rows)
    systolic = slots["gemm_systolic"]
    macs = sum(r["macs"] for r in rows)
    summary = {
        "tokens": M, "context": T, "packets": total, "packets_per_token": total / M,
        "compiled_packets": sum(r["compiled"] for r in rows) if args.compiled else None,
        "by_kind": by_kind, "slots_by_bucket": slots, "slot_fill": filled / (4 * total),
        "useful_macs": macs, "array_use": macs / (systolic * 1024),
        "systolic_packet_share": systolic / total,
    }
    print(f"\ntotal packets        {total:>12,}   ({total / M:,.0f} per token)")
    if args.compiled:
        c = summary["compiled_packets"]
        print(f"compiled kernels     {c:>12,}   ({c / total:.1f}x more)")
    print("by kernel type       " + ", ".join(f"{k} {100 * v / total:.1f}%" for k, v in sorted(by_kind.items(), key=lambda kv: -kv[1])))
    print("instructions by type " + ", ".join(f"{b} {100 * v / filled:.1f}%" for b, v in sorted(slots.items(), key=lambda kv: -kv[1])))
    print(f"slot fill            {100 * summary['slot_fill']:.1f}% of 4 slots per packet")
    print(f"systolic packets     {100 * systolic / total:.1f}% of packets carry a gemm.vv or lw.vi")
    print(f"array use            {100 * summary['array_use']:.2f}% of the 32x32 array's capacity in those packets")
    if args.json:
        args.json.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
