#!/usr/bin/env python3
"""`atalla-sim run`, but compiling C at the compiler's default optimisation level.

atalla-sim's toolchain.compile_c calls `atalla_cc --machine atalla -O 2 -p -S`.
At -O2 the GEMM kernels are miscompiled: main keeps its loop counters (ki, ...)
in x9..x15 across `jal load_weight_tile` / `fetch_weight_tile`, and the callee
uses those registers without saving them, so every loop exits after one trip.
atalla-models compiles the same C with `python -m ppci atalla_cc -m atalla -S`
(no -O, codegen/c_emitter.py::compile_c), which spills locals to the frame.
This wrapper drops `-O 2` (keeps `-p`, the packetizer atalla-sim needs) and
otherwise runs tools/run_kernel.py unchanged.

Usage: <atalla-sim venv>/bin/python run_atalla_sim.py <run_kernel args...>
Env ATALLA_SIM_ROOT: the atalla-sim checkout (default ../../atalla-sim-itap).
Env ATALLA_CYCLE_STRIP_STALL_ROWS=1: experiment (docs/packet_legality.md section 5):
    drop the compiler's all-NOP latency-stall packets from the packetized assembly
    before atalla-sim assembles it.  Every remaining packet is unchanged, so the
    image stays RTL-legal; decode 2's scoreboard holds a dependent packet instead.
"""
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get(
    "ATALLA_SIM_ROOT",
    Path(__file__).resolve().parents[2] / "atalla-sim-itap"))
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]

from atalla import toolchain  # noqa: E402

_orig_run = toolchain._run


def _run_no_O2(cmd, *a, **kw):
    cmd = list(cmd)
    for i in range(len(cmd) - 1):
        if cmd[i] == "-O" and cmd[i + 1] == "2":
            del cmd[i:i + 2]
            break
    return _orig_run(cmd, *a, **kw)


toolchain._run = _run_no_O2


def strip_stall_rows(asm: str, width: int = 4):
    """Remove packets made only of ``nop`` from compiler-packetized assembly.

    Same grouping as atalla-sim's assembler (scheduler/assembler.py::_packetize):
    after a label, every ``width`` instruction lines are one packet.  Returns the
    new text and the number of packets removed.
    """
    out, cur, removed = [], [], 0

    def flush_partial():
        out.extend(cur)
        cur.clear()

    for line in asm.splitlines():
        code = line.split(";", 1)[0].split("#", 1)[0].strip()
        head = code.split(" ", 1)[0]
        is_instr = bool(code) and not code.startswith(".") and not code.endswith(":") \
            and head not in ("global", "type")
        if not is_instr:
            if code.endswith(":"):
                flush_partial()        # alignment padding before a label: keep as is
            (cur if cur else out).append(line)
            continue
        cur.append(line)
        n_instr = sum(1 for c in cur if c.strip() and not c.strip().startswith((";", "#", ".")))
        if n_instr == width:
            if all(c.split(";", 1)[0].strip() in ("nop", "nop_s", "nop.s") for c in cur
                   if c.strip() and not c.strip().startswith((";", "#", "."))):
                removed += 1
            else:
                out.extend(cur)
            cur.clear()
    flush_partial()
    return "\n".join(out) + "\n", removed


if os.environ.get("ATALLA_CYCLE_STRIP_STALL_ROWS", "").strip().lower() in ("1", "yes", "true", "on"):
    _orig_compile_c = toolchain.compile_c

    def _compile_c_no_stall(c_path):
        text, removed = strip_stall_rows(_orig_compile_c(c_path))
        print("run_atalla_sim: removed %d all-NOP stall packets" % removed, file=sys.stderr)
        return text

    toolchain.compile_c = _compile_c_no_stall

import run_kernel  # noqa: E402

if __name__ == "__main__":
    sys.exit(run_kernel.main(sys.argv[1:]))
