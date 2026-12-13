#!/usr/bin/env python3
"""Check the hand-packed add, mul and layernorm kernels against the AtallaC ones.

Builds one DRAM image per case with random BF16 data, assembles both kernels
over it, runs both on the functional simulator and compares the output buffer
byte for byte. Prints executed packets for each.

    python bench/packed_ops_check.py                    # default cases
    python bench/packed_ops_check.py add:1024 ln:32x768 # op:total or ln:MxD
"""
from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "atalla-graph"))
sys.path.insert(0, str(ROOT / "bench"))
from codegen import c_emitter as ce  # noqa: E402
from gemm_packed_check import RUST, halfwords, run  # noqa: E402

DEFAULT = ["add:1024", "add:4096", "add:10", "add:32", "add:1344", "add:24576", "mul:1024", "mul:2080",
           "ln:32x32", "ln:1x32", "ln:5x64", "ln:32x128", "ln:7x256", "ln:3x288", "ln:4x512", "ln:2x768",
           "ln:32x768", "ln:70x32", "ln:1x1024"]


def bf16(x: np.ndarray) -> np.ndarray:
    return ce._to_bf16_array(__import__("torch").tensor(x.astype(np.float32)))


def eltwise_case(op: str, total: int, rng):
    width = min(total, 32)
    rows = math.ceil(total / width)
    a_addr = 0x1000
    b_addr = a_addr + ce._align_data(rows * width * 2)
    c_addr = b_addr + ce._align_data(rows * width * 2)
    img = ce.DRAMWriter()
    for i, v in enumerate((a_addr, b_addr, c_addr)):
        img.u32(ce.ADDR_TABLE + 4 * i, v)
    a = np.zeros(rows * width, dtype=np.float32)
    b = np.zeros(rows * width, dtype=np.float32)
    a[:total] = bf16(rng.standard_normal(total))
    b[:total] = bf16(rng.standard_normal(total))
    for i in range(rows * width):
        img.bf16(a_addr + 2 * i, float(a[i]))
        img.bf16(b_addr + 2 * i, float(b[i]))
    c_src = (ce._add_c if op == "add" else ce._mul_c)(total, width)
    asm = ce._ek.eltwise_packed_asm(op, total, width, a_addr, b_addr, c_addr)[0]
    return img, c_src, asm, c_addr, total


def layernorm_case(M: int, D: int, rng):
    eps = 1e-5
    in0 = 0x1000
    out0 = in0 + ce._align_data(M * D * 2)
    gm = out0 + ce._align_data(M * D * 2)
    bm = gm + ce._align_data(D * 2)
    scr = bm + ce._align_data(D * 2)
    img = ce.DRAMWriter()
    for i, v in enumerate((in0, out0, gm, bm, M)):
        img.u32(ce.ADDR_TABLE + 4 * i, v)
    x = bf16(rng.standard_normal(M * D) * 1.5 + 0.3)
    w = bf16(1.0 + 0.2 * rng.standard_normal(D))
    b = bf16(0.1 * rng.standard_normal(D))
    for i in range(M * D):
        img.bf16(in0 + 2 * i, float(x[i]))
    for i in range(D):
        img.bf16(gm + 2 * i, float(w[i]))
        img.bf16(bm + 2 * i, float(b[i]))
    ce._write_zeros(img, scr, 64)
    asm = ce._ek.layernorm_packed_asm(M, D, eps, in0, out0, gm, bm, scr)[0]
    return img, ce._layernorm_c(M, D, eps), asm, out0, M * D


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", nargs="*", default=DEFAULT)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not RUST.exists():
        print("build the Rust simulator first: (cd funcsim-rs && cargo build --release)", file=sys.stderr)
        return 2
    bad = 0
    print(f"{'case':>12} {'baseline':>10} {'packed':>8} {'ratio':>7}  output")
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        for case in args.cases:
            op, _, dims = case.partition(":")
            rng = np.random.default_rng(args.seed)
            if op == "ln":
                m, d = (int(v) for v in dims.lower().split("x"))
                img, c_src, asm, out, n = layernorm_case(m, d, rng)
            else:
                img, c_src, asm, out, n = eltwise_case(op, int(dims), rng)
            data = img.render_data_mem(include_zeros=True)
            in_p = ce._bc.compile_prepacked_asm(asm)[0]
            mem_p, pk_p = run(ce.render_testfile(in_p.split("\n.data")[0].strip(), data), work, "packed")
            in_b = ce._bc.compile_asm(ce.compile_c(c_src, str(work), "base"))[0]
            mem_b, pk_b = run(ce.render_testfile(in_b.split("\n.data")[0].strip(), data), work, "base")
            diff = sum(x != y for x, y in zip(halfwords(mem_b, out, n), halfwords(mem_p, out, n)))
            bad += diff > 0
            print(f"{case:>12} {pk_b:>10} {pk_p:>8} {pk_b / pk_p:>6.1f}x  "
                  f"{'identical' if diff == 0 else f'{diff} of {n} values differ'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
