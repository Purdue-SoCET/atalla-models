#!/usr/bin/env python3
"""Check the hand-packed GEMM kernel against the AtallaC baseline.

For each shape, builds one DRAM image with random BF16 data, assembles both
kernels over it, runs both on the functional simulator and compares the output
matrix byte for byte. Prints executed packets for each and the packet floor
from ``packet_profile.py``. Where outputs differ, both are compared with the
float64 product and the run fails only if the packed kernel is the worse one.

Known baseline defect this exposes: the compiled kernel spills vectors at a
fixed address (2,000,000), which is inside the weight matrix once a layer's
image passes about 2 MB, so the baseline corrupts some of its own outputs
there (for example 1x2304x768, outputs 1293 and 1294).

    python bench/gemm_packed_check.py                # default shape list
    python bench/gemm_packed_check.py 1x768x768      # MxNxK, any number
    python bench/gemm_packed_check.py --bias 64x3x27 # C preloaded with a bias row
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "atalla-graph"))
sys.path.insert(0, str(ROOT / "bench"))
from codegen import c_emitter as ce  # noqa: E402
from packet_profile import gemm_floor_instructions, packet_floor  # noqa: E402

RUST = ROOT / "funcsim-rs" / "target" / "release" / "atalla-funcsim"
DEFAULT = ["32x32x32", "32x128x32", "32x32x128", "1x32x32", "1x10x40", "1x40x40", "1x40x32",
           "64x2x18", "64x3x27", "256x1x9", "1024x1x27", "1x64x96", "8x40x70", "40x40x40",
           "64x64x64", "33x33x33", "1x128x256", "20x70x100"]


def build(M: int, N: int, K: int, bias: bool, seed: int):
    rng = np.random.default_rng(seed)
    A = ce._to_bf16_array(__import__("torch").tensor(rng.standard_normal((M, K)).astype(np.float32)))
    W = ce._to_bf16_array(__import__("torch").tensor((rng.standard_normal((K, N)) * 0.2).astype(np.float32)))
    ks = ce._gemm_k_stride(K)
    a_addr = 0x1000
    w_addr = a_addr + ce._align_data(M * ks * 2)
    c_addr = w_addr + ce._align_data(N * ks * 2)
    z_addr = c_addr + M * N * 2
    img = ce.DRAMWriter()
    ce._write_gemm_params(img, a_addr, w_addr, c_addr, M, N, K, z_addr)
    ce._write_matrix(img, a_addr, ce._padded_gemm_a(A, K), M, ks)
    ce._write_gemm_rhs_weight(img, w_addr, W)
    if bias:
        b = ce._to_bf16_array(__import__("torch").tensor(rng.standard_normal(N).astype(np.float32)))
        ce._write_matrix(img, c_addr, np.tile(b.reshape(1, N), (M, 1)), M, N)
    else:
        ce._write_zeros(img, c_addr, M * N)
    ce._write_zeros(img, z_addr, ce.TILE)
    exact = A.astype(np.float64) @ W.astype(np.float64) + (b.astype(np.float64) if bias else 0.0)
    return img, (a_addr, w_addr, c_addr), exact.ravel()


def run(in_text: str, work: Path, tag: str) -> tuple[dict[int, int], int]:
    f = work / f"{tag}.in"
    f.write_text(in_text)
    r = subprocess.run([str(RUST), "--input", str(f), "--out-prefix", str(work / tag), "--graph-stack", "--quiet", "--max-packets", "200000000"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{tag}: {r.stderr.strip()[:300]}")
    mem, in_data = {}, False
    for line in open(work / f"{tag}_mem.out"):
        if line.startswith("DATA MEM"):
            in_data = True
        elif in_data and ":" in line:
            a, v = line.split(":")
            mem[int(a, 16)] = int(v, 16)
    packets = 0
    for line in open(work / f"{tag}_perf.out"):
        k, _, v = line.partition(":")
        if k.strip() == "packets_executed":
            packets = int(v)
    return mem, packets


def halfwords(mem: dict[int, int], base: int, count: int) -> list[int]:
    out = []
    for i in range(count):
        a = base + 2 * i
        w = mem.get(a & ~3, 0)
        out.append((w >> (16 * ((a & 3) // 2))) & 0xFFFF)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shapes", nargs="*", default=DEFAULT, help="MxNxK")
    ap.add_argument("--bias", action="store_true", help="preload C with a bias row (conv case)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-baseline", action="store_true", help="skip the AtallaC kernel (large shapes)")
    args = ap.parse_args()
    if not RUST.exists():
        print(f"build the Rust simulator first: (cd funcsim-rs && cargo build --release)", file=sys.stderr)
        return 2
    bad = 0
    print(f"{'M x N x K':>16} {'baseline':>10} {'packed':>9} {'ratio':>7} {'floor':>8} {'x floor':>8}  output")
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        for shape in args.shapes:
            M, N, K = (int(x) for x in shape.lower().split("x"))
            img, (a, w, c), exact = build(M, N, K, args.bias, args.seed)
            data = img.render_data_mem(include_zeros=True)
            asm, _ = ce._ek.gemm_packed_asm(M, N, K, a, w, c, c_zero=not args.bias)
            in_p, _ = ce._bc.compile_prepacked_asm(asm)
            mem_p, pk_p = run(ce.render_testfile(in_p.split("\n.data")[0].strip(), data), work, "packed")
            out_p = halfwords(mem_p, c, M * N)
            floor = packet_floor(*gemm_floor_instructions(M, N, K))
            if args.no_baseline:
                print(f"{shape:>16} {'-':>10} {pk_p:>9} {'-':>7} {floor:>8} {pk_p / floor:>8.2f}  not compared")
                continue
            os.environ.pop("ATALLA_GEMM_SCHEDULE", None)
            raw = ce.compile_c(ce._gemm_c(M, N, K, "baseline"), str(work), "base")
            in_b = ce._bc.compile_asm(raw)[0]
            mem_b, pk_b = run(ce.render_testfile(in_b.split("\n.data")[0].strip(), data), work, "base")
            out_b = halfwords(mem_b, c, M * N)
            diff = sum(x != y for x, y in zip(out_b, out_p))
            verdict = "identical"
            if diff:
                err = [float(np.abs((np.array(o, dtype=np.uint32) << 16).view(np.float32) - exact).max())
                       for o in (out_b, out_p)]
                verdict = (f"{diff} of {M * N} values differ; largest error against exact math: "
                           f"baseline {err[0]:.3g}, packed {err[1]:.3g}")
                bad += err[1] > err[0]
            print(f"{shape:>16} {pk_b:>10} {pk_p:>9} {pk_b / pk_p:>6.1f}x {floor:>8} {pk_p / floor:>8.2f}  {verdict}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
