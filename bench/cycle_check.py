#!/usr/bin/env python3
"""Run assembled kernels (.in files) on the cycle-accurate simulator
(Purdue-SoCET/atalla-sim) and compare the DRAM they leave with funcsim-rs.

    python bench/cycle_check.py out/relu.in out/matmul.in
    python bench/cycle_check.py --atalla-sim ~/src/atalla-sim --limit 500000 out/*.in

For each program it prints the cycle count, how many packets the scheduler
model says the RTL would mangle (ops beyond a unit's or port's limit, which
the RTL drops), and how many BF16 halfwords of DRAM differ from the
functional result, with the largest numeric difference.

The two simulators read control-flow immediates differently, so the program
is translated first: this repo's functional sim counts jal and branch offsets
in instructions (5 bytes); atalla-sim, following the RTL and the upstream
assembler, reads jal as bytes and branches as 4-byte words. A branch further
than 102 packets cannot be expressed there and is reported as out of reach.

The simulators also order systolic-array weight columns differently (see
``weight_row`` in atalla-graph/kernels/packer.py). To check a GEMM kernel,
build it twice, normally and with ATALLA_WEIGHT_PUSH=reverse, and pass the
normal build's directory as --reference: the reversed instructions run on the
cycle simulator over the normal build's data and are compared with the
functional result of the normal build.
"""

from __future__ import annotations

import argparse
import struct
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gemm_packed_check import RUST, run  # noqa: E402  (puts functional_sim on sys.path)
from src.misc.opcode_table import OPCODES  # noqa: E402

JAL = next(k for k, v in OPCODES.items() if v[0] == "jal")
BRANCHES = {k for k, v in OPCODES.items() if v[1] == "BR"}


def _sext(v: int, bits: int) -> int:
    return v - (1 << bits) if v & (1 << (bits - 1)) else v


def translate(text: str) -> tuple[str, int]:
    """Rewrite jal and branch immediates for atalla-sim. Returns the new text
    and how many branches are out of its reach."""
    out, unreachable, in_data = [], 0, False
    for line in text.splitlines():
        body, _, comment = line.partition("#")
        if body.strip().startswith(".data"):
            in_data = True
        if in_data or ":" not in body:
            out.append(line)
            continue
        addr, words = body.split(":")
        new = []
        for w in words.split():
            x = int(w, 16)
            opc = x & 0x7F
            if opc == JAL:
                imm = _sext((x >> 15) & 0x1FFFFFF, 25) * 5
                x = (x & 0x7FFF) | ((imm & 0x1FFFFFF) << 15)
            elif opc in BRANCHES:
                units = _sext((((x >> 14) & 1) << 9) | ((x >> 31) & 0x1FF), 10)
                words4, rem = divmod(units * 5, 4)
                if rem or not -512 <= words4 <= 511:
                    unreachable += 1
                    words4 = max(-512, min(511, words4))
                x &= ~((1 << 14) | (0x1FF << 31))
                x |= (((words4 >> 9) & 1) << 14) | ((words4 & 0x1FF) << 31)
            new.append(f"{x:010X}")
        out.append(f"{addr}: {' '.join(new)}" + (f" #{comment}" if comment else ""))
    return "\n".join(out) + "\n", unreachable


def trim_stores() -> None:
    """Work around atalla-sim's DMA store writing whole bursts.

    Backend._accept_sram_read_response cuts a scratchpad row into DRAM bursts
    without first trimming it to the tile's column count, so a store of a row
    narrower than a burst (32 bytes) also overwrites the DRAM bytes after it.
    Loads are trimmed. This patches the store the same way, in this process only."""
    from memory.backend import Backend

    if getattr(Backend, "_trimmed", False):
        return
    orig = Backend._accept_sram_read_response

    def trimmed(self, tx_id, row_idx, row_bytes):
        tx = self._active_txs.get(tx_id)
        if tx is not None:
            row_bytes = row_bytes[: tx.cols * self.elem_bytes]
        return orig(self, tx_id, row_idx, row_bytes)

    Backend._accept_sram_read_response = trimmed
    Backend._trimmed = True


def _bf16(h: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (h & 0xFFFF) << 16))[0]


def check(path: Path, sim: Path, limit: int, work: Path, reference: Path | None = None,
          region: tuple[int, int] | None = None) -> dict:
    from atalla.atalla_platform import build_atalla_platform, c_entry_sregs
    from scheduler.core import load_program_text

    text = path.read_text()
    ref = reference / path.name if reference else None
    if ref and ref.exists():
        ref_text = ref.read_text()
        mem, packets = run(ref_text, work, path.stem)
        text = text.split("\n.data")[0] + "\n.data" + ref_text.split("\n.data", 1)[1]
    else:
        mem, packets = run(text, work, path.stem)
    cyc_text, unreachable = translate(text)
    res = {"name": path.name, "packets": packets, "unreachable": unreachable}
    if unreachable:
        res["status"] = "branch out of reach"
        return res
    instr, data = load_program_text(cyc_text)
    plat = build_atalla_platform(instr, data, init_sregs=c_entry_sregs(data), strict=False)
    t = time.time()
    try:
        res["cycles"] = plat.run_until_done(limit=limit)
        res["status"] = "ran"
    except Exception as e:  # the model raises on things it cannot do
        res["status"] = f"{type(e).__name__}: {str(e)[:160]}"
    res["seconds"] = time.time() - t
    v = plat.core.decode2.violations
    res["mangled"] = len(v)
    res["first_mangled"] = "; ".join(v[0][1])[:200] if v else ""
    stack = c_entry_sregs(data)[2] - 0x2000 if data else 0
    diff = total = 0
    worst = 0.0
    for a, w in mem.items():
        if a < 0x1000 or a & 3:  # the dump also lists overlapping half-aligned words
            continue
        if region and not region[0] <= a < region[0] + 2 * region[1]:
            continue
        got = int.from_bytes(plat.dram.read(a, 4), "little")
        for k in (0, 16):
            total += 1
            x, y = (w >> k) & 0xFFFF, (got >> k) & 0xFFFF
            if x != y:
                diff += 1
                fx, fy = _bf16(x), _bf16(y)
                worst = max(worst, abs(fx - fy) if fx == fx and fy == fy else float("inf"))
    res.update(diff=diff, total=total, worst=worst)
    return res


def static_contract(path: Path) -> dict:
    """Count the packets of a program that break the RTL's packet contract.

    Uses atalla-sim's transcription of the scheduler RTL (decode2.contract_violations).
    The RTL does not stall on such a packet: xbar_4x5_exec_comb hands each scalar
    execute unit the first slot that wants it and drops the rest, the source
    register allocator zeroes operands past its ports, and scheduler_core routes
    two lane ops. Static: every packet in the file counts once, and the rule of
    one SDMA per scratchpad is left out (the pad is a register value)."""
    import re

    from scheduler.core import load_program_text
    from scheduler.decode1 import decode1
    from scheduler.decode2 import DecodedPacket, contract_violations

    instr, _ = load_program_text(path.read_text())
    words = instr.values() if isinstance(instr, dict) else instr
    rules: dict[str, int] = {}
    total = bad = 0
    for w in words:
        pkt = DecodedPacket.from_words(*decode1(w))
        if pkt.empty:
            continue
        total += 1
        v = contract_violations(pkt)
        bad += bool(v)
        for msg in v:
            key = re.sub(r"^\d+ ", "", msg.split(":")[0])
            key = re.sub(r", \d+ .*$", "", key)
            rules[key] = rules.get(key, 0) + 1
    return {"name": path.name, "packets": total, "bad": bad, "rules": rules}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("programs", nargs="+", type=Path)
    ap.add_argument("--atalla-sim", type=Path, default=HERE.parent.parent / "atalla-sim")
    ap.add_argument("--reference", type=Path, help="directory of same-named programs to take the "
                    "functional result from")
    ap.add_argument("--region", metavar="ADDR:N", help="compare only N BF16 values from ADDR "
                    "(for example the output, leaving out scratch buffers)")
    ap.add_argument("--trim-stores", action="store_true",
                    help="trim DMA stores to the tile width (atalla-sim writes whole bursts; see trim_stores)")
    ap.add_argument("--static", action="store_true",
                    help="do not run: count packets that break the RTL packet contract, by rule")
    ap.add_argument("--limit", type=int, default=300_000, help="cycle limit per program")
    args = ap.parse_args()
    if not (args.atalla_sim / "src" / "atalla" / "atalla_platform.py").exists():
        print(f"atalla-sim not found at {args.atalla_sim}", file=sys.stderr)
        return 2
    if not RUST.exists():
        print("build the Rust simulator first: (cd funcsim-rs && cargo build --release)", file=sys.stderr)
        return 2
    sys.path.insert(0, str(args.atalla_sim / "src"))
    if args.static:
        tot = bad = 0
        rules: dict[str, int] = {}
        print(f"{'program':>24} {'packets':>8} {'illegal':>8}  rules broken")
        for p in args.programs:
            r = static_contract(p)
            tot += r["packets"]
            bad += r["bad"]
            for k, n in r["rules"].items():
                rules[k] = rules.get(k, 0) + n
            print(f"{r['name']:>24} {r['packets']:>8} {r['bad']:>8}  "
                  + ", ".join(f"{k} x{n}" for k, n in sorted(r["rules"].items(), key=lambda kv: -kv[1])))
        print(f"{'total':>24} {tot:>8} {bad:>8}  "
              + ", ".join(f"{k} x{n}" for k, n in sorted(rules.items(), key=lambda kv: -kv[1])))
        return 1 if bad else 0
    print(f"{'program':>24} {'packets':>8} {'cycles':>8} {'mangled':>8} {'DRAM differs':>14} {'max diff':>9}  status")
    if args.trim_stores:
        trim_stores()
    region = None
    if args.region:
        a, n = args.region.split(":")
        region = (int(a, 0), int(n, 0))
    bad = 0
    with tempfile.TemporaryDirectory() as td:
        for p in args.programs:
            r = check(p, args.atalla_sim, args.limit, Path(td), args.reference, region)
            ok = r["status"] == "ran" and r.get("diff", 1) == 0 and r.get("mangled", 1) == 0
            bad += not ok
            print(f"{r['name']:>24} {r['packets']:>8} {r.get('cycles', '-'):>8} {r.get('mangled', '-'):>8} "
                  f"{str(r.get('diff', '-')) + '/' + str(r.get('total', '-')):>14} {r.get('worst', 0):>9.3g}  "
                  f"{r['status']}" + (f" | {r['first_mangled']}" if r.get("first_mangled") else ""), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
