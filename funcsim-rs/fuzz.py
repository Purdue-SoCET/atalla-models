#!/usr/bin/env python3
"""Random-program differential test for the Rust functional sim.

The model kernels only execute about half of the ISA. This generates random
straight-line programs (forward branches only) that use every opcode, runs
them on the Python sim and on the Rust port, and compares all output files.

    python funcsim-rs/fuzz.py --programs 300 --seed 1

A program whose Python run raises (division by zero, out-of-range shift count,
and so on) is counted as skipped, not as a failure.
"""
from __future__ import annotations

import argparse, os, random, struct, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare  # noqa: E402

sys.path.insert(0, str(compare.SIM))
from src.misc.opcode_table import OPCODES  # noqa: E402

OP = {name: (code, ty) for code, (name, ty) in OPCODES.items()}
NOP = OP["nop.s"][0]
SREGS = list(range(1, 16))      # x1..x8 wide values, x9..x15 small values
VREGS = list(range(1, 8))
MREGS = list(range(0, 4))
DATA_BASE = 0x2000              # BF16 vectors for vreg.ld / scpad.ld
N_VEC = 48


def enc(name, f7=0, f15=0, f23=0, hi=0):
    """opcode | bits 14:7 | bits 22:15 | bits 30:23 | bits 39:31."""
    return OP[name][0] | (f7 & 0xFF) << 7 | (f15 & 0xFF) << 15 | (f23 & 0xFF) << 23 | (hi & 0x1FF) << 31


def enc_i(name, rd, rs1, imm):
    return OP[name][0] | rd << 7 | rs1 << 15 | (imm & 0xFFF) << 23


def enc_mi(name, rd, imm):
    return OP[name][0] | rd << 7 | (imm & 0x1FFFFFF) << 15


def enc_br(name, rs1, rs2, incr, packets_fwd):
    imm = packets_fwd * 4                      # decoded imm is multiplied by 5 bytes
    return OP[name][0] | (incr & 0x7F) << 7 | ((imm >> 9) & 1) << 14 | rs1 << 15 | rs2 << 23 | (imm & 0x1FF) << 31


def enc_vm(name, vd, rs1, rs2, num_cols, sid):
    return OP[name][0] | vd << 7 | rs1 << 15 | rs2 << 23 | (num_cols & 31) << 31 | (sid & 3) << 36


def load_const(r, value):
    """lui + addi that leave the 32-bit ``value`` in x<r>."""
    value &= 0xFFFFFFFF
    return [enc_mi("lui.s", r, value >> 7), enc_i("addi.s", r, r, value & 0x7F)]


def rand_f32_bits(rng):
    k = rng.random()
    if k < 0.03:
        return rng.choice([0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0x3F800000])
    if k < 0.10:
        return rng.getrandbits(32)
    x = rng.choice([1.0, 1.0, 8.0, 0.01, 300.0]) * rng.gauss(0, 1)
    return struct.unpack("<I", struct.pack("<f", x))[0]


def gen_program(rng):
    ins = []                                    # one instruction per packet unless grouped
    # x1..x4 hold ordinary floats, x5..x8 arbitrary words, x9..x15 small non-zero
    # integers. Operand choices below keep most programs free of Python errors.
    for r in SREGS[:4]:
        ins += load_const(r, struct.unpack("<I", struct.pack("<f", rng.gauss(0, 30)))[0])
    for r in SREGS[4:8]:
        ins += load_const(r, rng.getrandbits(32) if rng.random() < 0.6 else rand_f32_bits(rng))
    for r in SREGS[8:]:
        ins += load_const(r, rng.randrange(1, 40))
    # x20 = DATA_BASE, x21..x23 = scratchpad byte bases, x24/x25 = SDMA control words
    ins += load_const(20, DATA_BASE)
    for r in (21, 22, 23):
        ins += load_const(r, 64 * rng.randrange(0, 40))
    for r in (24, 25):
        sid, rows, cols = r - 24, rng.randrange(0, 32), rng.randrange(0, 32)
        fc = 0 if rng.random() < 0.7 else cols + rng.randrange(0, 4)
        ins += load_const(r, sid << 30 | rows << 25 | cols << 20 | fc)
    for v in VREGS:                             # fill vector registers from GMEM
        ins += load_const(26, DATA_BASE + 64 * rng.randrange(0, N_VEC))
        ins.append(enc_vm("vreg.ld", v, 26, 0, 31, 0))
    for m in MREGS[1:]:
        ins.append(enc("mv.stm", f7=m, f15=rng.choice(SREGS[:8])))

    s, v, m = (lambda: rng.choice(SREGS)), (lambda: rng.choice(VREGS)), (lambda: rng.choice(MREGS))
    names = [n for n in OP if n not in ("nop.s", "halt.s", "jalr")]
    body = []
    for _ in range(rng.randrange(40, 160)):
        n = rng.choice(names)
        ty = OP[n][1]
        if n in ("lui.s", "li.s"):
            w = enc_mi(n, rng.choice(SREGS[4:8]), rng.getrandbits(25))
        elif n == "jal":
            w = enc_mi(n, rng.choice(SREGS[4:8]), 4 * rng.randrange(1, 3))
        elif ty == "R":
            careful = rng.random() < 0.97          # a few programs still hit the error paths
            if n.endswith(".bf") or n == "bfts.s":
                rd = rng.choice(SREGS[4:8])        # keep x1..x4 as ordinary floats
                w = enc(n, rd, rng.choice(SREGS[:4]) if careful else s(), rng.choice(SREGS[:4]) if careful else s())
            elif n in ("div.s", "mod.s", "sll.s", "srl.s", "sra.s"):
                w = enc(n, rng.choice(SREGS[4:8]), s(), rng.choice(SREGS[8:]) if careful else s())
            else:
                w = enc(n, rng.choice(SREGS[4:8]), s(), s())
        elif ty == "I":
            imm = rng.randrange(0, 32) if n in ("slli.s", "srli.s", "srai.s") else rng.randrange(-2048, 2048)
            if n in ("divi.s", "modi.s") and imm == 0:
                imm = 7
            w = enc_i(n, rng.choice(SREGS[4:8]), s(), imm)
        elif ty == "BR":
            w = enc_br(n, rng.choice(SREGS[4:8]), s(), rng.randrange(0, 128), rng.randrange(1, 3))
        elif ty == "M":
            w = enc_i(n, rng.choice(SREGS[4:8]), 0, rng.randrange(0, 512) * 4)   # x0 base, low addresses
        elif ty in ("VV", "VMV"):
            w = enc(n, v() if ty == "VV" else m(), v(), v(), hi=m())
        elif ty in ("VS", "VMS"):
            w = enc(n, v() if ty == "VS" else m(), v(), s(), hi=m())
        elif ty == "VI":
            w = enc(n, v(), v(), rng.getrandbits(8) & 0x7F, hi=m())
        elif ty == "VTS":
            w = enc(n, rng.choice(SREGS[4:8]), v(), rng.randrange(0, 32))
        elif ty == "MTS":
            w = enc(n, f7=rng.choice(SREGS[4:8]), f15=m())
        elif ty == "STM":
            w = enc(n, f7=m(), f15=s())
        elif ty == "VM":
            if rng.random() < 0.5:                                # scratchpad row
                w = enc_vm(n, v(), rng.choice((21, 22, 23)), rng.choice(SREGS[8:]), rng.randrange(0, 32), rng.randrange(0, 2))
            else:                                                 # packed BF16 in GMEM
                w = enc_vm(n, v(), 20, 0, rng.randrange(0, 32), 0)
        elif ty == "SDMA":
            w = enc(n, f7=rng.choice((21, 22, 23)), f15=20, f23=rng.choice((24, 25)))
        else:
            continue
        body.append(w)
    packets = [[w] for w in ins]
    i = 0
    while i < len(body):                        # mix single- and multi-slot packets
        k = rng.choice((1, 1, 2, 4))
        packets.append(body[i:i + k])
        i += k
    packets += [[], [], [enc("halt.s")]]        # landing pad for the last forward branches
    lines = []
    for n, p in enumerate(packets):
        slots = p + [NOP] * (4 - len(p))
        lines.append(f"{n * 20:08X}: " + " ".join(f"{w:010X}" for w in slots))
    lines.append(".data")
    for a in range(0, 64 * (N_VEC + 40), 4):   # BF16 pairs packed little-endian in 32-bit words
        lo, hi = rand_f32_bits(rng) >> 16, rand_f32_bits(rng) >> 16
        lines.append(f"{DATA_BASE + a:08X}: {hi << 16 | lo:08X}")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--programs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep", type=Path, default=None, help="directory to keep failing programs in")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    ok = bad = skip = 0
    seen: set[str] = set()
    reasons: dict[str, int] = {}
    with tempfile.TemporaryDirectory() as td:
        for n in range(a.programs):
            f, pp, rp = f"{td}/p{n}.in", f"{td}/py{n}", f"{td}/rs{n}"
            text = gen_program(rng)
            open(f, "w").write(text)
            try:
                compare.run_python_isolated(f, pp, "none", 120)
            except Exception as e:
                skip += 1
                reasons[str(e)[:70]] = reasons.get(str(e)[:70], 0) + 1
                rust_ok = True
                try:
                    compare.run_rust(f, rp, "none")
                except Exception:
                    rust_ok = False
                if rust_ok:                     # Python rejected it but Rust ran to halt
                    bad += 1
                    print(f"FAIL  program {n}: python raised ({e}) but rust completed")
                    if a.keep:
                        a.keep.mkdir(parents=True, exist_ok=True)
                        open(a.keep / f"p{n}.in", "w").write(text)
                continue
            try:
                compare.run_rust(f, rp, "none")
            except Exception as e:
                bad += 1
                print(f"FAIL  program {n}: rust: {e}")
                if a.keep:
                    a.keep.mkdir(parents=True, exist_ok=True)
                    open(a.keep / f"p{n}.in", "w").write(text)
                continue
            diffs = [s for s in compare.SUFFIXES
                     if open(f"{pp}_{s}.out", "rb").read() != open(f"{rp}_{s}.out", "rb").read()]
            seen |= {l.split(":")[0] for l in open(f"{pp}_inst.out") if ":" in l}
            if diffs:
                bad += 1
                print(f"DIFF  program {n}: {', '.join(diffs)}")
                if a.keep:
                    a.keep.mkdir(parents=True, exist_ok=True)
                    open(a.keep / f"p{n}.in", "w").write(text)
            else:
                ok += 1
            for s in compare.SUFFIXES:
                for p in (pp, rp):
                    if os.path.exists(f"{p}_{s}.out"):
                        os.remove(f"{p}_{s}.out")
    missing = sorted(n for n in OP if n not in seen and n not in ("nop.s", "jalr"))
    print(f"{ok} identical, {bad} different, {skip} skipped (python raised), of {a.programs} programs")
    for reason, count in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  skipped x{count}: {reason}")
    print(f"opcodes executed in passing or differing runs: {len(seen)}; never executed: {missing or 'none'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
