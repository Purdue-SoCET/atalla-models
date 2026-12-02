#!/usr/bin/env python3
"""Cross-reference bundle for the compiler's validation kernels.

For every C kernel in <atalla-sim>/third_party/aihw-ppci-compiler/test_validation_kernels
(the programs the RTL team runs) this compiles ONE image with atalla-sim's own
flags (`atalla_cc --machine atalla -O 2 -p -S`), seeds DRAM with the compiler
harness's inputs, and records, from that one image:

  kernels/<k>/<k>.s           the packetized assembly that was run
  kernels/<k>/<k>.in.gz       the program image + seeded DRAM (atalla-sim/functional-sim .in)
  kernels/<k>/dram_final.txt.gz  final DRAM, non-zero 32-bit words, "ADDR: WORD" (atalla-sim)
  kernels/<k>/result.json     hashes, toolchain SHAs, functional-sim packets, atalla-sim
                              cycles on the default and the RTL-like machine, checks

Run with the atalla-sim venv:
  ATALLA_SIM_ROOT=<atalla-sim> <atalla-sim>/.venv/bin/python docs/crossref/build_kernels.py [kernel ...]
Extra C files (not in the harness: no numpy reference) can be given as paths.
CROSSREF_KERNEL_DIR names the output folder under docs/crossref (default "kernels").
"""
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["ATALLA_SIM_ROOT"]).resolve()
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]

import c_kernels  # noqa: E402
from atalla import config, toolchain  # noqa: E402
from atalla.atalla_platform import build_atalla_platform, c_entry_sregs  # noqa: E402
from scheduler import golden  # noqa: E402
from scheduler.assembler import assemble, to_in_text  # noqa: E402

RTL_LIKE = HERE.parents[1] / "cycle_sim" / "rtl_like.toml"
OUT = HERE / os.environ.get("CROSSREF_KERNEL_DIR", "kernels")
DEFAULT = ["add", "relu", "softmax", "layernorm", "maxpool", "maxpool_2x2",
           "conv_baseline", "conv_pipelined", "conv_pipelined_unrolled",
           "gemm_tiled_baseline", "gemm_tiled_pipelined", "gemm_tiled_pipelined_unrolled"]


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def git(path, *args):
    return subprocess.run(["git", "-C", str(path), *args], capture_output=True,
                          text=True).stdout.strip()


def dram_words(plat):
    """Final DRAM as sorted non-zero 32-bit words: 'ADDR: WORD' lines."""
    dram = plat.dram
    lines = []
    for block in sorted(dram._blocks):
        base = block * dram.block_bytes
        raw = bytes(dram._blocks[block])
        for off in range(0, len(raw), 4):
            w = int.from_bytes(raw[off:off + 4], "little")
            if w:
                lines.append("%08X: %08X" % (base + off, w))
    return "\n".join(lines) + "\n"


def run(instr, data, regs, cfg_path=None):
    cfg = config.load(cfg_path)
    kw = config.platform_kwargs(cfg)
    plat = build_atalla_platform(instr, data, **kw, perf=True, check=True,
                                 init_sregs=regs, strict=False)
    cycles = plat.run_until_done(limit=5_000_000, hang_after=50_000)
    return plat, cycles, config.summary(cfg)


def one(c_path: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    stem = c_path.stem
    asm = toolchain.compile_c(c_path)
    program = assemble(asm)
    data = c_kernels.inputs(c_path)
    regs = c_entry_sregs(data)
    image = to_in_text(program.instr, data)
    (out / f"{stem}.s").write_text(asm)
    with gzip.GzipFile(out / f"{stem}.in.gz", "wb", mtime=0) as f:
        f.write(image.encode())
    try:
        rel = "atalla-sim/" + str(c_path.relative_to(ROOT))
    except ValueError:
        rel = str(c_path.relative_to(HERE))
    res = dict(kernel=stem, source=rel,
               source_sha256=sha(c_path.read_bytes()),
               compile_flags="atalla_cc --machine atalla -O 2 -p -S",
               asm_sha256=sha(asm), image_sha256=sha(image),
               seeded_dram_words=len(data))
    plat, cycles, mach = run(program.instr, data, regs)
    ok, msg = c_kernels.check(c_path, plat)
    rep = plat.perf.report()
    words = dram_words(plat)
    with gzip.GzipFile(out / "dram_final.txt.gz", "wb", mtime=0) as f:
        f.write(words.encode())
    res["atalla_sim_default"] = dict(
        machine=mach, cycles=cycles, packets_issued=rep["issue"]["packets"],
        ops_issued=rep["issue"]["ops"], cycle_breakdown=rep["cycle_breakdown"],
        dram_bytes=rep["memory"]["dram_bytes"],
        packet_rule_violations=len(plat.core.decode2.violations),
        dependency_findings=len(plat.check.findings))
    res["numpy_reference"] = dict(result={True: "PASS", False: "FAIL", None: "not checked"}[ok],
                                  message=msg, known_compiler_bug=c_kernels.known_bug(c_path))
    res["dram_final_nonzero_words"] = words.count("\n")
    res["dram_final_sha256"] = sha(words)
    # functional sim on the identical image
    with tempfile.TemporaryDirectory() as tmp:
        g = golden.run_golden_state(program.instr, data, workdir=tmp, reductions="lanes",
                                    init_sregs=regs)
        perf = {}
        for line in (Path(tmp) / "perf.out").read_text().splitlines():
            k, _, v = line.partition(":")
            if v.strip():
                perf[k.strip()] = v.strip()
    diffs = golden.differences(plat, g)
    res["functional_sim"] = dict(
        packets_executed=int(float(perf.get("packets_executed", "nan"))),
        packets_executed_non_nop=int(float(perf.get("packets_executed_non_nop", "nan"))),
        instructions_executed=int(float(perf.get("instructions_executed", "nan"))),
        packets_static_total=int(float(perf.get("packets_static_total", "nan"))),
        bytes_moved=float(perf.get("bytes_moved", "nan")),
        final_state_differences_vs_atalla_sim=len(diffs), first_differences=diffs[:5])
    # the RTL-like machine, same image
    plat2, cycles2, mach2 = run(program.instr, data, regs, RTL_LIKE)
    rep2 = plat2.perf.report()
    res["atalla_sim_rtl_like"] = dict(
        machine=mach2, cycles=cycles2, packets_issued=rep2["issue"]["packets"],
        cycle_breakdown=rep2["cycle_breakdown"],
        dram_final_sha256=sha(dram_words(plat2)),
        dram_equals_default=dram_words(plat2) == words)
    (out / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def main():
    names = sys.argv[1:] or DEFAULT
    comp = ROOT / "third_party" / "aihw-ppci-compiler"
    fsim = ROOT / "third_party" / "atalla-functional-sim"
    tool = dict(atalla_sim=git(ROOT, "rev-parse", "HEAD"),
                atalla_sim_version=git(ROOT, "describe", "--always", "--tags"),
                compiler=git(comp, "rev-parse", "HEAD"), functional_sim=git(fsim, "rev-parse", "HEAD"),
                native_kernels=False)
    rows = []
    for n in names:
        p = Path(n) if n.endswith(".c") else c_kernels.KERNELS / f"{n}.c"
        try:
            r = one(p.resolve(), OUT / p.stem)
        except Exception as exc:  # report, keep going
            r = dict(kernel=p.stem, error="%s: %s" % (type(exc).__name__, str(exc)[:1500]))
            (OUT / p.stem).mkdir(parents=True, exist_ok=True)
            (OUT / p.stem / "result.json").write_text(json.dumps(r, indent=1) + "\n")
        r["toolchain"] = tool
        rows.append(r)
        d, f = r.get("atalla_sim_default", {}), r.get("functional_sim", {})
        print("%-32s cycles %-7s rtl-like %-7s fsim packets %-6s ref %s  fsim diffs %s %s" % (
            r["kernel"], d.get("cycles"), r.get("atalla_sim_rtl_like", {}).get("cycles"),
            f.get("packets_executed"), r.get("numpy_reference", {}).get("result"),
            f.get("final_state_differences_vs_atalla_sim"), r.get("error", "")), flush=True)
    idx = OUT / "index.json"
    old = {r["kernel"]: r for r in json.loads(idx.read_text())["kernels"]} if idx.exists() else {}
    old.update({r["kernel"]: r for r in rows})
    idx.write_text(json.dumps(dict(toolchain=tool, kernels=list(old.values())), indent=1) + "\n")


if __name__ == "__main__":
    main()
