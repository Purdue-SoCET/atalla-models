#!/usr/bin/env python3
"""Functional-sim run and packet-legality audit of generated GEMM programs under
both packetizers of this repo (``ATALLA_PACKETIZER=legacy|compiler``).

For each program dir <d> written by cycle_sim/gen_gemm.py:
  * builds and runs the kernel through the same ``c_emitter`` pipeline
    ``run_graph.py`` uses (``tests/kernels/test_gemm_schedule.py --sim-child``),
    once per packetizer, on the pinned functional simulator;
  * audits each image with the pinned compiler's ``ci/packet_legality.audit_image``;
  * audits ``<d>/O0/prog.in`` (the image atalla-sim ran, built by atalla-sim's
    compiler with ``-p``) with the same checker, if it exists;
  * writes <d>/packetizers.json: static packet rows, violating rows, dynamic
    packets, retired instructions, cosine against ref.npy, and whether the two
    packetizers give bit-identical output.

usage: python cycle_sim/fsim_packetizers.py <programs dir> [-j N] [program ...]
       (atalla-models venv; submodules of this checkout, or ATALLA_SIM_PATH /
        ATALLA_COMPILER_PATH; the sim checkout must be a directory named functional_sim)
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COMPILER = Path(os.environ.get("ATALLA_COMPILER_PATH", ROOT / "aihw-ppci-compiler")).resolve()
SIM = Path(os.environ.get("ATALLA_SIM_PATH", ROOT / "functional_sim")).resolve()
CHILD = ROOT / "tests" / "kernels" / "test_gemm_schedule.py"

AUDIT = r"""
import json, sys
from pathlib import Path
sys.path[:0] = [sys.argv[1], sys.argv[2]]
from ci.packet_legality import audit_image
out = {}
for p in sys.argv[3:]:
    n, errs = audit_image(Path(p))
    kinds = {}
    for e in errs:
        k = e.rsplit(": ", 1)[-1]
        kinds[k] = kinds.get(k, 0) + 1
    out[p] = dict(packet_rows=n, violating_rows=len(errs), kinds=kinds)
print(json.dumps(out))
"""


def audit(paths):
    paths = [str(p) for p in paths if Path(p).exists()]
    if not paths:
        return {}
    r = subprocess.run([sys.executable, "-c", AUDIT, str(SIM.parent), str(COMPILER), *paths],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-2000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def cos(a, b):
    a = a.astype(np.float64).ravel(); b = b.astype(np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else float("nan")


def one(d: Path):
    lay = json.loads((d / "layout.json").read_text())
    M, N, K, sched = lay["M"], lay["N"], lay["K"], lay["schedule"]
    ref = np.load(d / "ref.npy")
    res = dict(program=d.name, shape=f"{M}x{N}x{K}", schedule=sched)
    outs = {}
    for pk in ("legacy", "compiler"):
        work = d / f"fsim_{pk}"
        shutil.rmtree(work, ignore_errors=True)
        env = {**os.environ, "ATALLA_PACKETIZER": pk, "ATALLA_COMPILER_PATH": str(COMPILER),
               "ATALLA_SIM_PATH": str(SIM), "PYTHONPATH": str(COMPILER)}
        env.pop("ATALLA_GEMM_SCHEDULE", None)
        r = subprocess.run([sys.executable, str(CHILD), "--sim-child", str(M), str(N), str(K), sched,
                            str(d / "A.npy"), str(d / "W.npy"), str(work)],
                           capture_output=True, text=True, env=env)
        row = dict(rc=r.returncode)
        if r.returncode != 0:
            row["error"] = r.stderr[-600:]
            res[pk] = row
            continue
        C = np.load(work / "C.npy")
        outs[pk] = C
        perf = json.loads((work / "perf.json").read_text())
        img = work / f"gemm_{sched}_{M}x{N}x{K}.in"
        a = audit([img])[str(img)]
        c = cos(C, ref)
        row.update(packet_rows=a["packet_rows"], violating_rows=a["violating_rows"], violation_kinds=a["kinds"],
                   legal=a["violating_rows"] == 0,
                   dyn_packets=perf.get("packets_executed"), retired_instructions=perf.get("instructions_executed"),
                   bytes_loaded=perf.get("bytes_loaded"), bytes_written=perf.get("bytes_written"),
                   cos_vs_numpy=c, maxabs_vs_numpy=float(np.abs(C - ref).max()),
                   output_correct=bool(c == c and c >= 0.9999))
        res[pk] = row
        for f in work.iterdir():           # keep C.npy, perf.json and the image; drop register/memory dumps
            if f.suffix == ".out":
                f.unlink()
    res["bit_identical_legacy_vs_compiler"] = (
        bool(np.array_equal(outs["legacy"].view(np.uint32), outs["compiler"].view(np.uint32)))
        if len(outs) == 2 else None)
    sim_img = d / "O0" / "prog.in"
    if sim_img.exists():
        a = audit([sim_img])[str(sim_img)]
        res["atalla_sim_O0_image"] = dict(packet_rows=a["packet_rows"], violating_rows=a["violating_rows"],
                                          violation_kinds=a["kinds"], legal=a["violating_rows"] == 0)
    (d / "packetizers.json").write_text(json.dumps(res, indent=1) + "\n")
    lg, cp = res.get("legacy", {}), res.get("compiler", {})
    print(f"{d.name:36s} legacy: {lg.get('violating_rows')}/{lg.get('packet_rows')} bad rows, "
          f"{lg.get('dyn_packets')} dyn, ok={lg.get('output_correct')} | compiler: "
          f"{cp.get('violating_rows')}/{cp.get('packet_rows')} bad, {cp.get('dyn_packets')} dyn, "
          f"ok={cp.get('output_correct')} | same bits={res['bit_identical_legacy_vs_compiler']}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("programs")
    ap.add_argument("names", nargs="*")
    ap.add_argument("-j", type=int, default=1)
    a = ap.parse_args()
    root = Path(a.programs)
    ds = [root / n for n in a.names] if a.names else sorted(p for p in root.iterdir() if (p / "gemm.c").exists())
    with ThreadPoolExecutor(a.j) as ex:
        list(ex.map(one, ds))


if __name__ == "__main__":
    main()
