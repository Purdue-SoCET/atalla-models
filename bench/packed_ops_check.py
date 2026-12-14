#!/usr/bin/env python3
"""Check the hand-packed add, mul, layernorm, softmax, relu, gelu and maxpool kernels against the AtallaC ones.

Builds one DRAM image per case with random BF16 data, assembles both kernels
over it, runs both on the functional simulator and compares the output buffer
byte for byte. Prints executed packets for each.

    python bench/packed_ops_check.py                    # default cases
    python bench/packed_ops_check.py add:1024 ln:32x768 # op:total, ln:MxD, sm:ROWSxLEN,
                                                        # relu:TOTAL[xWIDTH], horner:N, pool:HxWxCxPOOLxSTRIDE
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
           "ln:32x768", "ln:70x32", "ln:1x1024",
           "sm:32x32", "sm:1x32", "sm:1x10", "sm:5x7", "sm:100x32", "sm:64x20", "sm:33x1",
           "relu:1024", "relu:40", "relu:4096", "relu:1344", "relu:256x16", "relu:192x8",
           "horner:4096", "horner:320", "horner:2048", "tanh:4096", "tanh:320",
           "pool:32x32x1x2x2", "pool:16x16x1x2x2", "pool:8x8x3x2x2", "pool:9x9x2x3x2", "pool:12x20x4x3x1",
           "sdpa:1", "sdpa:2", "thr:32", "thr:1024", "thr:1300", "mseb:32", "mseb:2048", "mseb:1300",
           "mse:32", "mse:1024", "mse:3000", "sum:1x32", "sum:32x32", "sum:7x96", "sum:20x10"]


HERE = Path(__file__).resolve().parent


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


def softmax_case(rows: int, n: int, rng):
    in0 = 0x1000
    scr = in0 + ce._align_data(rows * n * 2)
    img = ce.DRAMWriter()
    img.u32(ce.ADDR_TABLE, in0)
    img.u32(ce.ADDR_TABLE + 4, 0)
    x = bf16(rng.standard_normal(rows * n) * 3.0)
    for i in range(rows * n):
        img.bf16(in0 + 2 * i, float(x[i]))
    ce._write_zeros(img, scr, 64)
    asm = ce._ek.softmax_packed_asm(rows, n, in0, scr)[0]
    return img, ce._softmax_c_batched(rows, n), asm, in0, rows * n


def relu_case(total: int, width: int, rng):
    width = min(width, 32)
    rows = math.ceil(total / width)
    in0 = 0x1000
    out0 = in0 + ce._align_data(rows * width * 2)
    img = ce.DRAMWriter()
    img.u32(ce.ADDR_TABLE, in0)
    img.u32(ce.ADDR_TABLE + 4, out0)
    x = np.zeros(rows * width, dtype=np.float32)
    x[:total] = bf16(rng.standard_normal(total))
    x[::17] = -0.0
    for i in range(rows * width):
        img.bf16(in0 + 2 * i, float(x[i]))
    asm = ce._ek.rowmap_packed_asm("relu", total, width, in0, out0)[0]
    return img, ce._relu_c(total, width), asm, out0, total


def gelu_case(method: str, total: int, rng):
    width = 32
    rows = math.ceil(total / width)
    sp_rows = min(rows, 32)
    tiles = math.ceil(rows / sp_rows)
    tile_bytes = sp_rows * width * 2
    in0 = 0x1000
    out0 = in0 + ce._align_data(tiles * tile_bytes)
    img = ce.DRAMWriter()
    for i, v in enumerate((in0, out0, tiles, sp_rows, ce.sdma_ctl_val(0, sp_rows, width, width), tile_bytes)):
        img.u32(ce.ADDR_TABLE + 4 * i, v)
    coeffs = ce._GELU_HORNER_WORDS if method == "horner" else ce._GELU_TANH_WORDS
    for i, c in enumerate(coeffs):
        img.u32(ce.ADDR_TABLE + 24 + 4 * i, ce._f32_bits(c))
    x = np.zeros(tiles * sp_rows * width, dtype=np.float32)
    x[:total] = bf16(rng.standard_normal(total) * 2.5)
    x[::19] = -0.0
    for i in range(x.size):
        img.bf16(in0 + 2 * i, float(x[i]))
    asm = ce._ek.rowmap_packed_asm(f"gelu_{method}", x.size, width, in0, out0, coeffs)[0]
    return img, ce._ek.gelu_c(method=method), asm, out0, total


def pool_case(H: int, W: int, C: int, pool: int, stride: int, rng):
    h_out = (H - pool) // stride + 1
    in0 = 0x1000
    out0 = in0 + ce._align_data(C * H * W * 2)
    img = ce.DRAMWriter()
    img.u32(ce.ADDR_TABLE, in0)
    img.u32(ce.ADDR_TABLE + 4, out0)
    x = bf16(rng.standard_normal(C * H * W))
    x[::13] = -0.0
    for i in range(x.size):
        img.bf16(in0 + 2 * i, float(x[i]))
    ce._write_zeros(img, out0, C * h_out * W)
    asm = ce._ek.maxpool_packed_asm(H, W, C, pool, stride, in0, out0)[0]
    return img, ce._maxpool_c(H, W, C, pool, stride), asm, out0, C * h_out * W


def sdpa_case(seed: int, rng):
    n = 32
    q, k, v = (bf16(rng.standard_normal(n * n) * seed) for _ in range(3))
    inv = 1.0 / (n ** 0.5)
    img = ce.DRAMWriter()
    img.f32(0x0C00, inv)
    vt = np.ascontiguousarray(v.reshape(n, n).T).reshape(-1)
    for base, data in ((0x1000, q), (0x3000, k), (0x5000, vt), (0x7000, np.zeros(n * n, dtype=np.float32))):
        for i in range(n * n):
            img.bf16(base + 2 * i, float(data[i]))
    ce._write_zeros(img, 0x9000, 64)
    c_src = (Path(ce.__file__).resolve().parent.parent / "kernels" / "flash_sdpa_n32d32.c").read_text()
    asm = ce._ek.sdpa_packed_asm(float(np.float32(inv)), 0x1000, 0x3000, 0x5000, 0x7000, 0x9000)[0]
    return img, c_src, asm, 0x7000, n * n


def pair_case(kind: str, total: int, rng):
    width = 32
    rows = math.ceil(total / width)
    sp_rows = min(rows, 32)
    tiles = math.ceil(rows / sp_rows)
    a0 = 0x1000
    b0 = a0 + ce._align_data(rows * width * 2)
    out0 = b0 + ce._align_data(rows * width * 2)
    scale = {"thr": 0.0, "mse": 1.0 / total, "mseb": 2.0 / total}[kind]
    img = ce.DRAMWriter()
    words = [a0, b0, out0, tiles, sp_rows, ce.sdma_ctl_val(0, sp_rows, width, width),
             ce.sdma_ctl_val(1, sp_rows, width, width), sp_rows * width * 2]
    for i, v in enumerate(words):
        img.u32(ce.ADDR_TABLE + 4 * i, v)
    if kind != "thr":
        img.f32(ce.ADDR_TABLE + 32, scale)
        img.u32(ce.ADDR_TABLE + 36, ce.sdma_ctl_val(0, 1, 1, 1))
    a = np.zeros(rows * width, dtype=np.float32)
    b = np.zeros(rows * width, dtype=np.float32)
    a[:total] = bf16(rng.standard_normal(total))
    b[:total] = bf16(rng.standard_normal(total))
    a[::11] = -0.0
    b[::7] = -0.0
    for i in range(rows * width):
        img.bf16(a0 + 2 * i, float(a[i]))
        img.bf16(b0 + 2 * i, float(b[i]))
    scr = out0 + ce._align_data(64)
    ce._write_zeros(img, scr, 32)
    name = {"thr": "threshold_backward", "mse": "mse_loss", "mseb": "mse_loss_backward"}[kind]
    c_src = getattr(ce, f"_{name}_c")(total, width)
    asm = ce._ek.pair_packed_asm(name, sp_rows, tiles, a0, b0, out0, scale, scr)[0]
    return img, c_src, asm, out0, 1 if kind == "mse" else total


def sum_case(num_rows: int, num_cols: int, rng):
    width = min(num_cols, 32)
    in0 = 0x1000
    out0 = in0 + ce._align_data(num_rows * num_cols * 2)
    img = ce.DRAMWriter()
    words = [in0, out0, num_rows, math.ceil(num_cols / width), ce.sdma_ctl_val(0, num_rows, width, num_cols),
             ce.sdma_ctl_val(0, 1, width, num_cols), width * 2, width * 2]
    for i, v in enumerate(words):
        img.u32(ce.ADDR_TABLE + 4 * i, v)
    x = bf16(rng.standard_normal(num_rows * num_cols))
    for i in range(x.size):
        img.bf16(in0 + 2 * i, float(x[i]))
    asm = ce._ek.sum_dim_packed_asm(num_rows, num_cols, in0, out0)[0]
    return img, ce._sum_dim_c(num_rows, num_cols), asm, out0, num_cols


def cycles_on_atalla_sim(text: str, out: int, n: int, expect: list) -> tuple[int, int]:
    """Run a program on atalla-sim (sibling checkout). Returns (cycles, output
    values that differ from ``expect``). Reductions round differently there."""
    import cycle_check as cc

    sim = HERE.parent.parent / "atalla-sim" / "src"
    if str(sim) not in sys.path:
        sys.path.insert(0, str(sim))
    from atalla.atalla_platform import build_atalla_platform, c_entry_sregs
    from scheduler.core import load_program_text

    cc.trim_stores()
    instr, data = load_program_text(cc.translate(text)[0])
    plat = build_atalla_platform(instr, data, init_sregs=c_entry_sregs(data), strict=False)
    cyc = plat.run_until_done(limit=3_000_000)
    if plat.core.decode2.violations:
        raise RuntimeError(f"illegal packet: {plat.core.decode2.violations[0]}")
    got = [int.from_bytes(plat.dram.read(out + 2 * i, 2), "little") for i in range(n)]
    return cyc, sum(x != y for x, y in zip(expect, got))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", nargs="*", default=DEFAULT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cycles", action="store_true",
                    help="also run the packed kernel on atalla-sim (../atalla-sim) and report cycles")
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
            if op == "sdpa":
                img, c_src, asm, out, n = sdpa_case(int(dims), rng)
            elif op in ("thr", "mse", "mseb"):
                img, c_src, asm, out, n = pair_case(op, int(dims), rng)
            elif op == "sum":
                img, c_src, asm, out, n = sum_case(*(int(v) for v in dims.split("x")), rng)
            elif op == "relu":
                t, _, w = dims.partition("x")
                img, c_src, asm, out, n = relu_case(int(t), int(w or 32), rng)
            elif op in ("horner", "tanh"):
                img, c_src, asm, out, n = gelu_case(op, int(dims), rng)
            elif op == "pool":
                img, c_src, asm, out, n = pool_case(*(int(v) for v in dims.split("x")), rng)
            elif op == "sm":
                m, d = (int(v) for v in dims.lower().split("x"))
                img, c_src, asm, out, n = softmax_case(m, d, rng)
            elif op == "ln":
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
            extra = ""
            if args.cycles:
                text = ce.render_testfile(in_p.split("\n.data")[0].strip(), data)
                cyc, off = cycles_on_atalla_sim(text, out, n, halfwords(mem_p, out, n))
                extra = f"  {cyc:>8} cycles ({cyc / pk_p:.1f}/packet), {off} of {n} values differ there"
            print(f"{case:>12} {pk_b:>10} {pk_p:>8} {pk_b / pk_p:>6.1f}x  "
                  f"{'identical' if diff == 0 else f'{diff} of {n} values differ'}{extra}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
