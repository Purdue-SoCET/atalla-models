#!/usr/bin/env python3
"""Run an atalla-models `.in` image on atalla-sim exactly as it was emitted.

`atalla-sim run prog.in` starts with every register at zero, because its `.in`
loader is meant for hand-written assembly kernels.  The images atalla-models
emits are compiled C: the functional-sim harness (`run_graph._run_emulator`)
sets the stack pointer x2 one page above the highest data address and x33 one
page above that before the first packet.  atalla-sim does the same for its own
C programs (`atalla_platform.c_entry_sregs`).  This wrapper applies that entry
state to a `.in` image and otherwise runs tools/run_kernel.py unchanged, so the
packets executed are byte for byte the ones atalla-models wrote.

A packet that breaks the RTL packet contract makes atalla-sim stop with
PacketContractError (decode2.py), so a run that reaches `halt` is also a
dynamic legality check of every packet it executed.

Usage: <atalla-sim venv>/bin/python run_in_image.py <image.in> [run_kernel args...]
Env ATALLA_SIM_ROOT: the atalla-sim checkout.
"""
import os
import sys
from pathlib import Path

ROOT = Path(os.environ["ATALLA_SIM_ROOT"])
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]

import run_kernel  # noqa: E402
from atalla.atalla_platform import c_entry_sregs  # noqa: E402

_orig_load = run_kernel.load_program


def _load_with_c_entry(kernel, *a, **kw):
    loaded = _orig_load(kernel, *a, **kw)
    if str(kernel).endswith(".in") and loaded.init_sregs is None:
        loaded.init_sregs = c_entry_sregs(loaded.data)
    return loaded


run_kernel.load_program = _load_with_c_entry

if __name__ == "__main__":
    sys.exit(run_kernel.main(sys.argv[1:]))
