#!/usr/bin/env python3
"""Packet profiler and ISA floor ("roofline") for a benchmark run directory.

Reads ``<run>/metrics.json`` (written by ``run_graph.py --metrics-json``) and
reports, per graph op type and per retire bucket, where dynamic packets go and
how far each kernel is from the minimum the ISA allows.

    python bench/packet_profile.py docs/baselines/<run>            # tables
    python bench/packet_profile.py docs/baselines/<run> --mnemonics # + re-run sim for mnemonic mix
    python bench/packet_profile.py docs/baselines/<run> --json out.json

Two floors are reported, both in packets.  A packet has 4 slots but holds at
most one systolic op (``lw.vi`` / ``gemm.vv``) and two vector-memory ops
(``vreg.ld`` / ``vreg.st``), per ``functional_sim/src/misc/packet_checker.py``,
so a floor is max(instructions / 4, systolic ops, vector-memory ops / 2).

* payload floor  = that bound on the payload instructions actually retired, where
  payload = SDMA + vector mem + vector ALU + systolic + move/convert.  This
  keeps the kernel's vector algorithm as is and removes every scalar, branch
  and empty slot.  It is measured, so it exists for every op.
* ISA floor      = the same bound on the minimum payload instructions for the op, from the
  closed-form counts in ``isa_floor_instructions``.  Only for gemm / add / mul.

Neither floor charges scalar address generation or loop branches: the row
index of ``vreg.ld``/``vreg.st`` comes from a scalar register, so a real
kernel needs some scalar work.  The gap between a tuned kernel and these
floors is what an address-generation / hardware-loop ISA extension would buy.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SLOTS = 4
TILE = 32

BUCKETS = ("branch_control", "sdma", "scalar_mem", "scalar_alu",
           "vector_mem", "vector_alu", "gemm_systolic", "move_convert")
PAYLOAD = ("sdma", "vector_mem", "vector_alu", "gemm_systolic", "move_convert")
OVERHEAD = ("branch_control", "scalar_mem", "scalar_alu")


def packet_floor(instr: int, systolic: int, vec_mem: int) -> int:
    """Packets needed for a payload mix under the per-packet unit limits."""
    return max(math.ceil(instr / SLOTS), systolic, math.ceil(vec_mem / 2))


def gemm_floor_instructions(M: int, N: int, K: int, tile: int = TILE) -> tuple[int, int, int]:
    """Minimum payload instructions for C[M,N] = A[M,K] @ W[K,N] with the
    current ISA (weights enter the array one column per ``lw.vi``; ``gemm.vv``
    is matmul-only so K accumulation is an explicit ``add.vv``; the partial
    sum lives in the scratchpad between K tiles).
    Returns (instructions, systolic ops, vector-memory ops).
    """
    Mt, Nt, Kt = (math.ceil(d / tile) for d in (M, N, K))
    total = sys_ops = vmem = 0
    for mi in range(Mt):
        rows = min(tile, M - mi * tile)
        for _ in range(Nt):
            for ki in range(Kt):
                total += 1 + 2 * tile            # scpad.ld W, 32x (vreg.ld + lw.vi)
                total += 1                       # scpad.ld A
                total += rows * 3                # vreg.ld a, gemm.vv, vreg.st c
                sys_ops += tile + rows
                vmem += tile + 2 * rows
                if ki > 0:
                    total += rows * 2            # vreg.ld c, add.vv
                    vmem += rows
            total += 1                           # scpad.st C
    return total, sys_ops, vmem


def eltwise_floor_instructions(rows: int, width: int, operands: int,
                               tile: int = TILE) -> tuple[int, int, int]:
    """Minimum payload for a row-wise binary op: per 32-column tile,
    ``operands`` SDMA loads, per row ``operands`` vreg.ld + 1 op + 1 vreg.st,
    1 SDMA store."""
    total = vmem = 0
    for ri in range(math.ceil(rows / tile)):
        r = min(tile, rows - ri * tile)
        for _ in range(math.ceil(width / tile)):
            total += operands + r * (operands + 2) + 1
            vmem += r * (operands + 1)
    return total, 0, vmem


def isa_floor_instructions(km: dict) -> tuple[int, int, int] | None:
    kind = km.get("map_kind") or km.get("op")
    shape = km.get("shape") or []
    if kind == "gemm" and km.get("map_M"):
        return gemm_floor_instructions(int(km["map_M"]), int(km["map_N"]), int(km["map_K"]),
                                       int(km.get("map_TILE") or TILE))
    if kind in ("add", "mul") and len(shape) == 2:
        # tensor*scalar needs one operand stream; tensor+tensor needs two.
        operands = 1 if kind == "mul" else 2
        return eltwise_floor_instructions(int(shape[0]), int(shape[1]), operands)
    return None


def profile(metrics: dict) -> dict:
    rows = []
    for km in metrics.get("kernel_metrics", []):
        if km.get("backend") != "emulator" or not km.get("packets_executed"):
            continue
        b = {k: int(km.get(f"dyn_retired_{k}", 0) or 0) for k in BUCKETS}
        payload = sum(b[k] for k in PAYLOAD)
        isa = isa_floor_instructions(km)
        pk = int(km["packets_executed"])
        ins = int(km["instructions_executed"])
        rows.append({
            "name": km["name"], "op": km["op"], "shape": km.get("shape"),
            "packets": pk, "instructions": ins, "buckets": b,
            "payload_instr": payload,
            "slots_per_packet": ins / pk,
            "payload_floor_packets": packet_floor(payload, b["gemm_systolic"], b["vector_mem"]),
            "isa_floor_instr": isa[0] if isa else None,
            "isa_floor_packets": packet_floor(*isa) if isa else None,
        })
    by_op: dict[str, dict] = {}
    for r in rows:
        o = by_op.setdefault(r["op"], {"op": r["op"], "nodes": 0, "packets": 0, "instructions": 0,
                                       "payload_floor_packets": 0, "isa_floor_packets": 0,
                                       "isa_known": True, "buckets": Counter()})
        o["nodes"] += 1
        o["packets"] += r["packets"]
        o["instructions"] += r["instructions"]
        o["payload_floor_packets"] += r["payload_floor_packets"]
        if r["isa_floor_packets"] is None:
            o["isa_known"] = False
        else:
            o["isa_floor_packets"] += r["isa_floor_packets"]
        o["buckets"].update(r["buckets"])
    tot_pk = sum(r["packets"] for r in rows)
    tot_ins = sum(r["instructions"] for r in rows)
    buckets = Counter()
    for r in rows:
        buckets.update(r["buckets"])
    # Best available floor per node: ISA closed form if known, else measured payload.
    best = sum(r["isa_floor_packets"] or r["payload_floor_packets"] for r in rows)
    return {
        "model": metrics.get("model"),
        "total_packets": tot_pk, "total_instructions": tot_ins,
        "slots_per_packet": tot_ins / tot_pk if tot_pk else 0,
        "buckets": dict(buckets),
        "payload_floor_packets": sum(r["payload_floor_packets"] for r in rows),
        "best_floor_packets": best,
        "by_op": sorted(({**o, "buckets": dict(o["buckets"])} for o in by_op.values()),
                        key=lambda o: -o["packets"]),
        "nodes": rows,
    }


def mnemonic_mix(run_dir: Path, names: list[str]) -> dict[str, Counter]:
    """Re-run each node's ``out/<name>.in`` on the functional sim and return
    retired-mnemonic counts (the sim tracks them but run_graph does not dump them)."""
    sim = Path(os.environ.get("ATALLA_SIM_PATH", REPO / "functional_sim"))
    sys.path.insert(0, str(sim))
    import contextlib, io, tempfile
    from src.functional_sim import run as run_emulator
    from src.misc.memory import Memory
    from src.components.scalar_register_file import ScalarRegisterFile, mask_register_file
    from src.components.vector_register_file import VectorRegisterFile
    from src.components.execute import ExecuteUnit
    from src.components.scpad import Scratchpad

    out: dict[str, Counter] = {}
    with tempfile.TemporaryDirectory() as td:
        for name in names:
            in_file = run_dir / "out" / f"{name}.in"
            if not in_file.exists():
                continue
            mem = Memory(str(in_file))
            sregs, mregs, vregs = ScalarRegisterFile(), mask_register_file(), VectorRegisterFile()
            eu = ExecuteUnit()
            # Same stack setup as run_graph._run_emulator.
            top = max(mem.data_mem.keys()) if mem.data_mem else 0
            base = ((top + 0x1000) & ~0xFFF) + 0x1000
            sregs.write(2, base)
            sregs.write(33, base + 0x1000)
            p = f"{td}/{name}"
            with contextlib.redirect_stdout(io.StringIO()):
                run_emulator(mem, sregs, mregs, vregs, Scratchpad(slots_per_bank=32),
                             Scratchpad(slots_per_bank=32), eu, 0, SLOTS,
                             f"{p}_mem", f"{p}_s", f"{p}_v", f"{p}_m", f"{p}_0", f"{p}_1", f"{p}_perf")
            out[name] = Counter(eu.inst_metrics.metrics)
    return out


def _pct(a: float, b: float) -> str:
    return f"{100 * a / b:5.1f}%" if b else "   n/a"


def render(p: dict, mnem: dict[str, Counter] | None = None) -> str:
    L = []
    tp, ti = p["total_packets"], p["total_instructions"]
    L.append(f"model {p['model']}: {tp:,} packets, {ti:,} instructions retired, "
             f"{p['slots_per_packet']:.2f} of {SLOTS} slots filled per packet")
    L.append("")
    L.append("By slot type (share of retired instructions)")
    for k in sorted(BUCKETS, key=lambda k: -p["buckets"].get(k, 0)):
        tag = "payload " if k in PAYLOAD else "overhead"
        L.append(f"  {k:<16}{tag} {p['buckets'].get(k, 0):>9,} {_pct(p['buckets'].get(k, 0), ti)}")
    pay = sum(p["buckets"].get(k, 0) for k in PAYLOAD)
    L.append(f"  payload total            {pay:>9,} {_pct(pay, ti)}")
    L.append("")
    L.append("By op (packets; floors in packets; x = packets / floor)")
    L.append(f"  {'op':<10}{'nodes':>5}{'packets':>10}{'share':>8}{'payload floor':>15}{'x':>7}{'ISA floor':>11}{'x':>7}")
    for o in p["by_op"]:
        isa = o["isa_floor_packets"] if o["isa_known"] else None
        L.append(f"  {o['op']:<10}{o['nodes']:>5}{o['packets']:>10,}{_pct(o['packets'], tp):>8}"
                 f"{o['payload_floor_packets']:>15,}{o['packets'] / o['payload_floor_packets']:>7.1f}"
                 + (f"{isa:>11,}{o['packets'] / isa:>7.1f}" if isa else f"{'-':>11}{'-':>7}"))
    L.append(f"  {'total':<10}{len(p['nodes']):>5}{tp:>10,}{'':>8}{p['payload_floor_packets']:>15,}"
             f"{tp / p['payload_floor_packets']:>7.1f}{p['best_floor_packets']:>11,}{tp / p['best_floor_packets']:>7.1f}")
    L.append("  (total ISA floor uses the payload floor for ops without a closed form)")
    if mnem:
        L.append("")
        L.append("Top mnemonics per op (share of that op's retired instructions)")
        per_op: dict[str, Counter] = defaultdict(Counter)
        for r in p["nodes"]:
            per_op[r["op"]].update(mnem.get(r["name"], {}))
        for o in p["by_op"]:
            c = per_op[o["op"]]
            n = sum(c.values())
            top = ", ".join(f"{m} {100 * v / n:.0f}%" for m, v in c.most_common(8))
            L.append(f"  {o['op']:<10} {top}")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--mnemonics", action="store_true", help="re-run out/*.in on the sim for the mnemonic mix")
    ap.add_argument("--json", type=Path, default=None, help="also write the profile as JSON")
    a = ap.parse_args(argv)
    metrics = json.loads((a.run_dir / "metrics.json").read_text())
    p = profile(metrics)
    mnem = mnemonic_mix(a.run_dir, [r["name"] for r in p["nodes"]]) if a.mnemonics else None
    print(render(p, mnem))
    if a.json:
        if mnem:
            p["mnemonics"] = {k: dict(v) for k, v in mnem.items()}
        a.json.write_text(json.dumps(p, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
