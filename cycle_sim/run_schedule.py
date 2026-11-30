#!/usr/bin/env python3
"""Run a single-program graph schedule (PR #6: run_graph.py --mode schedule) on atalla-sim.

The schedule directory holds graph_schedule.c, dram.bin (byte image from DRAM
address 0), schedule.json (node output addresses) and, when it was emitted with
--verify-schedule, schedule_outputs.npz (reference_<node> = BF16 PyTorch).

Until 2026-11-29 the .in that atalla-models wrote was packetized by
functional_sim's schedule_program, and atalla-sim rejects those packets (they
break the RTL's packet rules).  By default this therefore recompiles
graph_schedule.c with atalla-sim's own compiler
submodule (`atalla_cc -p`), loads dram.bin, runs, reads every node output back
from DRAM and compares it with the PyTorch reference.

  --as-emitted         do not recompile: run <schedule dir>/graph_schedule.in, the image
                       atalla-models itself packetized, through cycle_sim/run_in_image.py.
                       Since 2026-11-29 the default packetizer is the compiler's, so this
                       image obeys the RTL packet rules; with ATALLA_PACKETIZER=legacy it
                       does not and atalla-sim stops with PacketContractError
  --opt O0|O2          O0 drops atalla-sim's `-O 2` (cycle_sim/run_atalla_sim.py)
  --lwvi-last-first    rewrite the generated weight-load loops to push SP1 rows
                       last-to-first (lw.vi shifts in at column 0 on
                       functional_sim >= 30d9f2c and on atalla-sim)
  --fix-imm12          rewrite `x * 2048` as `(x << 11)`: the maxpool kernel's
                       `ch * 2048` compiles to `muli.s ..., 2048`, which does not
                       fit the signed 12-bit immediate and atalla-sim's assembler
                       rejects it (the functional sim accepts it unwrapped)

usage: <atalla-sim venv python> run_schedule.py <schedule dir> <out dir> [options] [run_kernel args]
Env ATALLA_SIM_ROOT: the atalla-sim checkout.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

_LOOP = re.compile(
    r"(?P<i>[ \t]*)int wi = 0;\n"
    r"[ \t]*while \(wi < tile_sz\) \{\n"
    r"(?P<load>[ \t]*vec wvec = vector_load\([^;]*\bwi\b[^;]*\);\n"
    r"[ \t]*load_weights\(wvec\);\n)"
    r"[ \t]*wi = wi \+ 1;\n")


def patch_lwvi(src: str):
    def repl(m):
        i = m.group("i")
        return (f"{i}int wc = 0;\n{i}while (wc < tile_sz) {{\n"
                f"{i}    int wi = tile_sz - 1 - wc;\n{m.group('load')}"
                f"{i}    wc = wc + 1;\n")
    return _LOOP.subn(repl, src)


def metrics(ref, got):
    a = np.asarray(ref, np.float64).ravel()
    b = np.asarray(got, np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    d = np.abs(a - b)
    return dict(
        cos=float(a @ b / (na * nb)) if na and nb else (1.0 if na == nb else 0.0),
        max_abs=float(d.max()) if d.size else 0.0,
        rel_l2=float(np.linalg.norm(a - b) / na) if na else float(np.linalg.norm(b)),
        relmax=float(d.max() / np.abs(a).max()) if d.size and np.abs(a).max() else 0.0)


def descriptors(sched):
    seen, out = set(), []

    def walk(v):
        if isinstance(v, dict):
            if "node" in v and "address" in v:
                if v["node"] not in seen:
                    seen.add(v["node"]); out.append(v)
            else:
                for c in v.values():
                    walk(c)
        elif isinstance(v, list):
            for c in v:
                walk(c)
    for k in sched["kernels"]:
        walk(k["output"])
    walk(sched.get("outputs"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sched"); ap.add_argument("out")
    ap.add_argument("--opt", choices=["O0", "O2"], default="O0")
    ap.add_argument("--lwvi-last-first", action="store_true")
    ap.add_argument("--fix-imm12", action="store_true")
    ap.add_argument("--as-emitted", action="store_true")
    a, rest = ap.parse_known_args()
    a.rest = rest
    root = Path(os.environ["ATALLA_SIM_ROOT"])
    sched_dir, out = Path(a.sched).resolve(), Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    src = (sched_dir / "graph_schedule.c").read_text()
    patched = 0
    if a.lwvi_last_first:
        src, patched = patch_lwvi(src)
    imm_fixed = 0
    if a.fix_imm12:
        src, imm_fixed = re.subn(r"\b(\w+) \* 2048\b", r"(\1 << 11)", src)
    (out / "graph_schedule.c").write_text(src)
    np.save(out / "dram_u8.npy", np.fromfile(sched_dir / "dram.bin", dtype=np.uint8))
    sched = json.loads((sched_dir / "schedule.json").read_text())
    descs = [d for d in descriptors(sched) if d["dtype"] in ("bfloat16", "float32")]
    dt = {"bfloat16": "bf16", "float32": "f32"}
    cmd = [sys.executable,
           str(HERE / "run_atalla_sim.py") if a.opt == "O0" else str(root / "tools" / "run_kernel.py"),
           "graph_schedule.c", "--input", "dram_u8.npy@0:u8",
           "--save", "prog.in", "--save-asm", "prog.s",
           "--report", "--perf-json", "perf.json", "--check"]
    if a.as_emitted:
        # The emitted image carries its own DRAM contents in the .data section.
        cmd = [sys.executable, str(HERE / "run_in_image.py"), str(sched_dir / "graph_schedule.in"),
               "--report", "--perf-json", "perf.json", "--check"]
    for d in descs:
        shape = "x".join(str(s) for s in d["shape"]) or "1"
        cmd += ["--output", f"{d['address']:#x}:{shape}:{dt[d['dtype']]}=out_{d['node']}.npy"]
    cmd += [r for r in a.rest if r != "--"]
    t0 = time.time()
    with open(out / "run.log", "w") as log:
        rc = subprocess.run(cmd, cwd=out, stdout=log, stderr=subprocess.STDOUT).returncode
    res = dict(schedule_dir=str(sched_dir), opt="as-emitted" if a.as_emitted else a.opt,
               as_emitted=bool(a.as_emitted), lwvi_last_first=bool(a.lwvi_last_first),
               weight_loops_patched=patched, imm12_fixed=imm_fixed, rc=rc, wall_s=round(time.time() - t0, 1), nodes={})
    log = (out / "run.log").read_text()
    m = re.search(r": (\d+) cycles \(", log)
    res["cycles"] = int(m.group(1)) if m else None
    res["first_log_lines"] = log.splitlines()[:6]
    res["last_log_lines"] = log.splitlines()[-4:]
    res["packet_contract_error"] = next((l for l in log.splitlines() if "PacketContractError" in l
                                         or "takes one instruction a packet" in l), None)
    npz = sched_dir / "schedule_outputs.npz"
    if npz.exists():
        ref = np.load(npz)
        for d in descs:
            f = out / f"out_{d['node']}.npy"
            if f.exists() and f"reference_{d['node']}" in ref:
                r = ref[f"reference_{d['node']}"]
                res["nodes"][d["node"]] = metrics(r, np.load(f).astype(np.float32).reshape(r.shape))
        res["all_nodes_pass"] = bool(res["nodes"]) and all(
            n["cos"] >= 0.999 and n["rel_l2"] <= 0.02 and n["relmax"] <= 0.05
            for n in res["nodes"].values())
    (out / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "first_log_lines"}, indent=1))
    return rc


if __name__ == "__main__":
    sys.exit(main())
