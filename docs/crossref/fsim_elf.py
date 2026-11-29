#!/usr/bin/env python3
"""Run a linked ELF (atalla-sim models build) on the functional simulator bundled
with atalla-sim and print its perf counters (packets executed etc.) as JSON.

usage: ATALLA_SIM_ROOT=<atalla-sim> <atalla-sim>/.venv/bin/python fsim_elf.py output.elf [ADDR:N ...]
ADDR:N reads N BF16 values from data memory at ADDR after the run.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(os.environ["ATALLA_SIM_ROOT"]).resolve()
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
from atalla.atalla_platform import c_entry_sregs  # noqa: E402
from scheduler import golden  # noqa: E402
from scheduler.elf import load_elf  # noqa: E402

prog = load_elf(sys.argv[1])
regs = c_entry_sregs(prog.data)
with tempfile.TemporaryDirectory() as tmp:
    g = golden.run_golden_state(prog.instr, prog.data, workdir=tmp, reductions="lanes", init_sregs=regs)
    perf = {}
    for line in (Path(tmp) / "perf.out").read_text().splitlines():
        k, _, v = line.partition(":")
        if v.strip():
            perf[k.strip()] = float(v)
out = dict(status_x10=g["sregs"].get(10), perf=perf, reads={})
for spec in sys.argv[2:]:
    addr, n = (int(x, 0) for x in spec.split(":"))
    vals = []
    for i in range(n):
        a = addr + 2 * i
        w = g["mem"].get(a & ~3, 0)
        vals.append((w >> (16 * ((a >> 1) & 1))) & 0xFFFF)
    out["reads"][spec] = ["%04x" % v for v in vals]
print(json.dumps(out, indent=1))
