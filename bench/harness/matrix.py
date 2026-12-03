"""The support matrix: what each path x target combination is, as data.

``STATIC`` is the table printed in docs/HARNESS.md (a unit test compares the
two). Whether a combination is *available on this machine* is decided by the
adapters' ``supports()`` (probes in doctor.py); :func:`rows` joins both.
"""
from __future__ import annotations

from . import models

PATHS = ("fx", "elf", "mlir")
TARGETS = ("fsim", "cycle", "rtl")

FX_RTL_REASON = ("FX per-node `.in` images have never been loaded on the RTL testbench (only linked "
                 "ELFs and hand-assembled kernel images have), and the single-program "
                 "graph_schedule.in hangs as emitted.")
MLIR_MODEL_REASON = ("No MLIR text for this model: export needs torch-mlir, which is not installed; "
                     "AlexNet MLIR compiles to C but was never run on a simulator.")
ELF_SIZE_REASON = ("atalla-inference build_model.py takes only --scale and --seed; transformer sizes "
                   "are fixed in its run_schedule.py.")
ELF_BRANCH_HINT = ("the transformer models need the feat/transformer-blocks branches of "
                   "atalla-inference and atalla-kernels")

RTL_MEMORY_MODEL = ("behavioural DDR model; the RTL build script sets MEM_BYTES = 1 << 22 (4 MB), "
                    "the prebuilt binary itself is not inspected")

# (path, target) -> level, what the leg reports, limits the tool prints
STATIC: dict[tuple[str, str], dict] = {
    ("fx", "fsim"): {
        "level": "supported",
        "reports": "packets, instructions, bytes, FLOPs, per-layer accuracy, strict verdict from run_graph.py",
        "limits": ("Per-node programs with host hand-off; numpy/host nodes are not simulated.",),
    },
    ("fx", "cycle"): {
        "level": "experimental",
        "reports": "atalla-sim cycles per emulated node and their sum",
        "limits": (
            "cycle counts for the per-node programs; values are checked on the functional simulator only",
            "Sum of cold-start per-node programs; host-executed ops are not counted.",
            "Legacy-packetized images are rejected by atalla-sim.",
            "An unexplained DRAM difference near the vector-spill area was seen under --golden, "
            "so there is no full-memory parity claim.",
            "Run so far on basic only (atalla-sim a7f2209 on 2026-12-01, 42245aa on 2026-12-02).",
        ),
    },
    ("fx", "rtl"): {"level": "unsupported", "reports": "n/a", "limits": (FX_RTL_REASON,)},
    ("elf", "fsim"): {
        "level": "supported",
        "reports": "whole-ELF packets, instructions, bytes, FLOPs; per-layer accuracy vs PyTorch bf16",
        "limits": ("Needs an interpreter with torch and pillow.",
                   "Only --scale and --seed; model sizes are fixed by atalla-inference."),
    },
    ("elf", "cycle"): {
        "level": "supported",
        "reports": "atalla-sim cycles, stalls, breakdown, per-function profile, per-layer accuracy",
        "limits": ("The cycle count depends on the simulator commit and config; the simulator short "
                   "SHA is printed with every number.",
                   "gpt2_block misses the tolerance on one layer (verdict fail, the leg still ran)."),
    },
    ("elf", "rtl"): {
        "level": "supported",
        "reports": "RTL cycles (\"Halted and flushed after N\"), AXI burst lines, memory dump, "
                   "per-tensor output check vs the PyTorch reference",
        "limits": (
            RTL_MEMORY_MODEL + "; Verilator in Docker",
            "The testbench binary is prebuilt: results carry its SHA-256, not a proof of which RTL "
            "commit it was built from.",
            "Only programs whose image stays below 0x1f0000.",
            "No register state is dumped, so the program's exit status is not observable.",
            "RTL and atalla-sim cycle counts are reported side by side and not expected to match.",
            "Recorded 2026-11-30, not rerun: gpt2_attn, gpt2_block, vit_micro miss the PyTorch "
            "tolerance on RTL; alexnet_small takes about 18 minutes.",
        ),
    },
    ("mlir", "fsim"): {
        "level": "experimental",
        "reports": "packets, pass/fail from run_model.py (bit compare against golden or scalar host reference)",
        "limits": (
            "runs existing MLIR text only (fixtures); none of the seven benchmark models goes "
            "through MLIR on this machine",
            "No per-layer metrics; uses the MLIR toolchain's own pinned simulators.",
            "Accelerated kernels need --mlir-inputs and --mlir-expected to be judged; the verdict "
            "is the MLIR runner's, except that a PASS that compared no output element is not_checked.",
        ),
    },
    ("mlir", "cycle"): {
        "level": "experimental",
        "reports": "atalla-sim (the MLIR toolchain's pin) cycles, pass/fail",
        "limits": (
            "runs existing MLIR text only (fixtures); none of the seven benchmark models goes "
            "through MLIR on this machine",
            "No per-layer metrics; uses the MLIR toolchain's own pinned simulators.",
        ),
    },
    ("mlir", "rtl"): {
        "level": "experimental",
        "reports": "RTL cycles; output check not_checked in v1",
        "limits": (
            "One ad hoc run exists (outputs matched the golden by hand); there is no checker.",
            RTL_MEMORY_MODEL + "; Verilator in Docker",
        ),
    },
}

# pair, path -> what a cross-check compares and what decides its verdict
CROSS_CHECKS = [
    ("fsim-cycle", "elf", "same ELF sha; raw DRAM halfwords of every tensor region from both legs",
     "bit equality of the same tensor set"),
    ("cycle-rtl", "elf", "same ELF sha; raw DRAM halfwords of every tensor region (atalla-sim leg vs "
     "RTL dump); cycle delta and ratio", "bit equality only; the cycle gap is informational"),
    ("fsim-rtl", "elf", "same ELF sha; raw DRAM halfwords of every tensor region (functional-sim leg "
     "vs RTL dump)", "bit equality of the same tensor set"),
    ("fsim-cycle", "fx", "same images hash; cycles listed",
     "not_comparable (exit 4): values are not read back from atalla-sim for FX programs"),
    ("any", "mlir", "program sha and cycles only", "not_comparable (exit 4) in v1: no tensor files"),
    ("across paths (compare)", "fx vs elf vs mlir", "headline numbers side by side",
     "no value compare: different programs and different compiler commits"),
]

NOT_IN_V1 = [
    ("prebuilt ELF / .in input (--program FILE)",
     "the harness builds every program from a registry model or MLIR text; a prebuilt file has no "
     "tensor manifest, so nothing could be checked"),
    ("per-kernel programs", "single kernels and GEMM shape programs are run by cycle_sim/ scripts, "
     "not by this command"),
    ("multi-model sweeps in one command", "one group is one model on one path; loop in the shell"),
    ("RTL for FX images", FX_RTL_REASON),
    ("MLIR export of the seven benchmark models", MLIR_MODEL_REASON),
    ("RTL with the real DDR model", "it needs Questa and the encrypted Micron model; only the "
     "behavioural DDR is available"),
    ("atalla-sim machine config selection for ELF legs (RTL-like 8 KB icache config)",
     "ELF legs run atalla-inference's verify_model.py, which uses the simulator's default config; "
     "the config is recorded, not selectable"),
]


def known_model(spec) -> bool:
    """True when some path knows the model name: a registry model, or free MLIR text
    (``--path mlir --mlir-file``, where the name only labels the run)."""
    return spec.model in models.ALL_MODELS or (spec.path == "mlir" and spec.mlir_file is not None)


def level(path: str, target: str) -> str:
    return STATIC[(path, target)]["level"]


def rows(cfg, model: str | None = None, path: str | None = None, registry=None) -> list[dict]:
    """One row per model x path x target with level, availability, reason and caveats."""
    from . import adapters
    reg = registry or adapters.REGISTRY
    names = [model] if model else list(models.ALL_MODELS)
    out = []
    for m in names:
        for p in ([path] if path else [x for x in PATHS if x in reg.paths]):
            for t in [x for x in TARGETS if x in reg.targets]:
                spec = adapters.RunSpec(model=m, path=p, targets=(t,))
                s = reg.combined_support(p, t, spec, cfg)
                out.append({"model": m, "path": p, "target": t, "level": s.level,
                            "available": bool(s.usable), "reason": s.reason,
                            "caveats": list(s.caveats)})
    return out


def as_json(cfg, model=None, path=None, registry=None) -> dict:
    return {"rows": rows(cfg, model, path, registry),
            "cross_checks": [{"pair": a, "path": b, "compared": c, "verdict_basis": d}
                             for a, b, c, d in CROSS_CHECKS],
            "not_in_v1": [{"item": a, "reason": b} for a, b in NOT_IN_V1]}


def render(data: dict) -> str:
    out = []
    w = max([len(r["model"]) for r in data["rows"]] + [5])
    out.append(f"{'model':<{w}}  {'path':<5}{'target':<7}{'level':<14}available here")
    for r in data["rows"]:
        if r["level"] == "unsupported":
            avail = "no"
        else:
            avail = "yes" if r["available"] else "no"
        line = f"{r['model']:<{w}}  {r['path']:<5}{r['target']:<7}{r['level']:<14}{avail}"
        if r["reason"]:
            line += f"  ({r['reason']})"
        out.append(line)
    seen = []
    for r in data["rows"]:
        if r["level"] == "unsupported":
            continue
        for c in r["caveats"]:
            key = (r["path"], r["target"], c)
            if key not in seen:
                seen.append(key)
    if seen:
        out.append("")
        out.append("limits:")
        last = None
        for p, t, c in seen:
            if (p, t) != last:
                out.append(f"  {p} -> {t}:")
                last = (p, t)
            out.append(f"    - {c}")
    out.append("")
    out.append("cross-checks (opt-in with --cross-check, never default):")
    for c in data["cross_checks"]:
        out.append(f"  {c['pair']:<10} {c['path']:<18} {c['compared']}; verdict: {c['verdict_basis']}")
    out.append("")
    out.append("Not in v1:")
    for n in data["not_in_v1"]:
        out.append(f"  - {n['item']}: {n['reason']}")
    return "\n".join(out)
