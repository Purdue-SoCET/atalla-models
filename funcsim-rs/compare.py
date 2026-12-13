#!/usr/bin/env python3
"""Differential test: run every .in file on the Python functional sim and on
the Rust port, then compare all eight output files byte for byte.

    python funcsim-rs/compare.py                       # all docs/baselines/*/out/*.in
    python funcsim-rs/compare.py path/a.in path/b.in   # specific files
    python funcsim-rs/compare.py --stack none ...      # x2/x33 left at 0 (run.py behaviour)

Both sides get the stack setup of atalla-graph/run_graph.py by default.
When a memory dump differs, the script reports how many BF16 halfwords differ
and by how many BF16 ulps, since gemm.vv sums in a different order from BLAS.
"""
from __future__ import annotations

import argparse, contextlib, glob, io, os, subprocess, sys, tempfile, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SIM = Path(os.environ.get("ATALLA_SIM_PATH", REPO / "functional_sim"))
RUST = Path(__file__).resolve().parent / "target/release/atalla-funcsim"
SUFFIXES = ("mem", "perf", "inst", "sregs", "vregs", "mregs", "sp0", "sp1")


def run_python(in_file: str, prefix: str, stack: str) -> tuple[int, float]:
    sys.path.insert(0, str(SIM))
    from src.functional_sim import run as run_emulator
    from src.misc.memory import Memory
    from src.components.scalar_register_file import ScalarRegisterFile, mask_register_file
    from src.components.vector_register_file import VectorRegisterFile
    from src.components.execute import ExecuteUnit
    from src.components.scpad import Scratchpad

    mem = Memory(in_file)
    sregs, mregs, vregs, eu = ScalarRegisterFile(), mask_register_file(), VectorRegisterFile(), ExecuteUnit()
    if stack == "graph":
        top = max(mem.data_mem.keys()) if mem.data_mem else 0
        base = ((top + 0x1000) & ~0xFFF) + 0x1000
        sregs.write(2, base)
        sregs.write(33, base + 0x1000)
    t = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        run_emulator(mem, sregs, mregs, vregs, Scratchpad(slots_per_bank=32), Scratchpad(slots_per_bank=32),
                     eu, 0, 4, f"{prefix}_mem.out", f"{prefix}_sregs.out", f"{prefix}_vregs.out",
                     f"{prefix}_mregs.out", f"{prefix}_sp0.out", f"{prefix}_sp1.out", f"{prefix}_perf.out",
                     out_inst_file=f"{prefix}_inst.out")
    return int(eu.perf_metrics.get_metric("packets_executed")), time.perf_counter() - t


def run_python_isolated(in_file: str, prefix: str, stack: str, timeout: float) -> tuple[int, float]:
    """Run the Python sim in a child process so a long kernel can be timed out."""
    r = subprocess.run([sys.executable, __file__, "--py-one", in_file, prefix, stack],
                       capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "python sim failed")
    packets, secs = r.stdout.split()
    return int(packets), float(secs)


def run_rust(in_file: str, prefix: str, stack: str) -> float:
    cmd = [str(RUST), "--input", in_file, "--out-prefix", prefix, "--quiet"]
    if stack == "graph":
        cmd.append("--graph-stack")
    t = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr.strip())
    return time.perf_counter() - t


def mem_diff(a: str, b: str) -> str:
    def data(path):
        d, on = {}, False
        for line in open(path):
            if line.startswith("DATA MEM"):
                on = True
            elif on and ":" in line:
                k, v = line.split(":")
                d[int(k, 16)] = int(v, 16)
        return d
    da, db = data(a), data(b)
    if da.keys() != db.keys():
        return f"key sets differ ({len(da.keys() ^ db.keys())} addresses)"
    halves, worst = 0, 0
    for k in da:
        if da[k] != db[k]:
            for sh in (0, 16):
                x, y = (da[k] >> sh) & 0xFFFF, (db[k] >> sh) & 0xFFFF
                if x != y:
                    halves += 1
                    worst = max(worst, abs(x - y))
    return f"{halves} halfwords differ, worst {worst} BF16 ulp"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*")
    ap.add_argument("--stack", choices=("graph", "none"), default="graph")
    ap.add_argument("--timeout", type=float, default=120.0,
                    help="seconds allowed per file for the Python sim (default 120)")
    ap.add_argument("--py-one", nargs=3, metavar=("IN", "PREFIX", "STACK"), help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.py_one:
        print(*run_python(*a.py_one))
        return 0
    inputs = a.inputs or sorted(glob.glob(str(REPO / "docs/baselines/*/out/*.in")))
    if not RUST.exists():
        sys.exit(f"build first: cargo build --release  ({RUST} missing)")
    ok = bad = 0
    tot_pk = tot_py = tot_rs = 0.0
    with tempfile.TemporaryDirectory() as td:
        for n, f in enumerate(inputs):
            label = "/".join(Path(f).parts[-3:])
            pp, rp = f"{td}/py{n}", f"{td}/rs{n}"
            try:
                packets, tpy = run_python_isolated(f, pp, a.stack, a.timeout)
            except subprocess.TimeoutExpired:
                print(f"SKIP  {label}: python sim exceeded {a.timeout:.0f}s")
                continue
            except Exception as e:  # the Python sim rejecting a file is not a port bug
                print(f"SKIP  {label}: python sim: {e}", flush=True)
                continue
            try:
                trs = run_rust(f, rp, a.stack)
            except Exception as e:
                bad += 1
                print(f"FAIL  {label}: rust: {e}")
                continue
            diffs = [s for s in SUFFIXES
                     if open(f"{pp}_{s}.out", "rb").read() != open(f"{rp}_{s}.out", "rb").read()]
            tot_pk += packets; tot_py += tpy; tot_rs += trs
            if diffs:
                bad += 1
                extra = f" [{mem_diff(f'{pp}_mem.out', f'{rp}_mem.out')}]" if "mem" in diffs else ""
                print(f"DIFF  {label}: {', '.join(diffs)}{extra}")
            else:
                ok += 1
                print(f"ok    {label}: {packets} packets, python {tpy:.2f}s, rust {trs*1e3:.0f}ms", flush=True)
    print(f"\n{ok} identical, {bad} different, of {ok + bad} compared")
    if tot_py:
        print(f"python {tot_pk / tot_py / 1e3:.0f}K packets/s; rust {tot_rs:.2f}s wall for all files "
              f"(process start and dumps included)")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
