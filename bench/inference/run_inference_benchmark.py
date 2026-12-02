#!/usr/bin/env python
"""Benchmark the inference stack other Atalla teams use (atalla-inference ELF path).

Given checkouts of atalla-inference, atalla-kernels, the compiler, the
functional simulator and atalla-sim, this

1. builds one linked model ELF with atalla-inference (`basic`, `alexnet_small`,
   or a trained checkpoint + image through `inference.py`),
2. runs that ELF on the functional simulator and on cycle-accurate atalla-sim,
3. ingests atalla-inference's `numerical_report.json` / `kernel_manifest.json`
   / `inference.json` and atalla-sim's PerfMonitor / Profiler reports into a
   run directory with the same `summary.json` schema as `bench/run_benchmark.py`
   (`cycles` and `stalls` now measured; extras under `inference_stack`).

Outputs under --out-root/<model>__<tag>__<YYYYMMDD-HHMM>/:
    run.log       stdout+stderr of the stack runner (first line = exact command)
    config.json   provenance: every repo SHA/branch/dirty flag, the SHAs pinned
                  by atalla-inference's gitlinks, expected-SHA check, command
    summary.json  harness schema (see docs/inference_stack_benchmarks.md)
    layers.csv    one row per scheduled kernel call
    raw/          the upstream artifacts and simulator reports that were ingested
The build tree (ELF, objects, simulator dumps) goes to --work-root, which is
not meant to be committed.

Examples:
    python bench/inference/run_inference_benchmark.py --stack-root ../stack --model basic
    python bench/inference/run_inference_benchmark.py --stack-root ../stack \
        --model alexnet_small --scale 0.01
    python bench/inference/run_inference_benchmark.py --stack-root ../stack \
        --weights weights/shapes-low.pt --image tests/tri_wide.jpg --tag shapes-low-tri_wide

`--stack-root DIR` is shorthand for DIR/{atalla-inference,atalla-kernels,
aihw-ppci-compiler,atalla-functional-sim,atalla-sim,atalla-training-datasets};
each can also be given separately.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import platform
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import sb_ingest  # noqa: E402

DEFAULT_OUT_ROOT = REPO_ROOT / "docs" / "baselines-inference"
DEFAULT_WORK_ROOT = REPO_ROOT / "out" / "inference-work"     # out/ is git-ignored

# name -> (directory under --stack-root, submodule path inside atalla-inference)
REPOS = {
    "atalla_inference": ("atalla-inference", None),
    "atalla_kernels": ("atalla-kernels", "atalla-kernels"),
    "compiler": ("aihw-ppci-compiler", "aihw-ppci-compiler"),
    "functional_sim": ("atalla-functional-sim", "atalla-functional-sim"),
    "atalla_sim": ("atalla-sim", "atalla-sim"),
    "datasets": ("atalla-training-datasets", "atalla-training-datasets"),
}

# The mutually compatible set verified in docs/atalla_repo_map_2026-11-29.md §8.1.
VERIFIED_SET_2026_11_29 = {
    "atalla_inference": "0707ac4",
    "atalla_kernels": "760e389",
    "compiler": "4830deaa",
    "functional_sim": "d3bff9d",
    "atalla_sim": "42245aa",
    "datasets": "c660570",
}


def _git(repo: Path, *args: str) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=30)
    except Exception:  # noqa: BLE001
        return None
    return (r.stdout.strip() or None) if r.returncode == 0 else None


def repo_info(path: Path | None) -> dict:
    if path is None or not path.is_dir():
        return {"path": str(path) if path else None, "sha": None}
    real = path.resolve()
    top = _git(real, "rev-parse", "--show-toplevel")
    if top is None or Path(top).resolve() != real:
        # not the root of its own checkout (e.g. an uninitialised submodule directory)
        return {"path": str(real), "sha": None}
    return {
        "path": str(real),
        "sha": _git(real, "rev-parse", "HEAD"),
        "short_sha": _git(real, "rev-parse", "--short", "HEAD"),
        "branch": _git(real, "rev-parse", "--abbrev-ref", "HEAD"),
        "describe": _git(real, "describe", "--tags", "--always"),
        "commit_date": _git(real, "log", "-1", "--format=%cI"),
        "dirty": bool(_git(real, "status", "--porcelain", "--untracked-files=no",
                           "--ignore-submodules=all")),
    }


def pinned_gitlinks(inference_root: Path) -> dict:
    """SHAs atalla-inference pins for its submodules (git ls-tree HEAD)."""
    out = {}
    txt = _git(inference_root, "ls-tree", "HEAD") or ""
    for line in txt.splitlines():
        meta, _, path = line.partition("\t")
        parts = meta.split()
        if len(parts) == 3 and parts[1] == "commit":
            out[path] = parts[2]
    return out


def prepare_stack(paths: dict, link: bool) -> list[str]:
    """atalla-inference reads the compiler and kernels from fixed paths under
    its own root. Make sure those resolve to the checkouts we were given."""
    problems = []
    root = paths["atalla_inference"]
    for name, (_, sub) in REPOS.items():
        if sub is None or paths.get(name) is None:
            continue
        slot, want = root / sub, paths[name].resolve()
        if slot.is_symlink() or (slot.is_dir() and any(slot.iterdir())):
            if slot.resolve() != want:
                a, b = repo_info(slot).get("sha"), repo_info(want).get("sha")
                if a != b:
                    problems.append(f"{slot} is at {a}, but --{name.replace('_', '-')}-root is at {b}")
            continue
        if not link:
            problems.append(f"{slot} is empty: run `git submodule update --init {sub}` in "
                            f"atalla-inference, or pass --link-submodules to symlink {want}")
            continue
        if slot.is_dir():
            slot.rmdir()
        os.symlink(want, slot, target_is_directory=True)
    return problems


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stack-root", type=Path, default=None)
    for name, (d, _) in REPOS.items():
        p.add_argument(f"--{name.replace('_', '-')}-root", type=Path, default=None, help=f"default: <stack-root>/{d}")
    p.add_argument("--model", default=None,
                   help="a model name of the atalla-inference checkout (its MODEL_NAMES; the stack runner "
                        "rejects a name the checkout does not list)")
    p.add_argument("--weights", default=None, help="trained checkpoint, relative to atalla-inference or absolute")
    p.add_argument("--image", default=None, help="input image for --weights, relative to atalla-inference or absolute")
    p.add_argument("--scale", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--atol", type=float, default=0.01, help="atalla-inference default")
    p.add_argument("--rtol", type=float, default=0.03, help="atalla-inference default")
    p.add_argument("--limit", type=int, default=20_000_000, help="cycle / packet limit")
    p.add_argument("--backends", default="cycle-accurate,functional")
    p.add_argument("--dump-tensors", action="store_true",
                   help="also write per-node tensor files under raw/ (off by default; see sb_stack_runner.py)")
    p.add_argument("--tag", default=None)
    p.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    p.add_argument("--run-dir", default=None)
    p.add_argument("--work-root", default=str(DEFAULT_WORK_ROOT))
    p.add_argument("--python", default=sys.executable,
                   help="interpreter with torch, numpy and pillow for the stack runner")
    p.add_argument("--expect", choices=("verified-2026-11-29", "none"), default="verified-2026-11-29",
                   help="SHA set the checkouts must be at")
    p.add_argument("--allow-sha-mismatch", action="store_true",
                   help="run anyway and record the mismatch in notes")
    p.add_argument("--link-submodules", action="store_true",
                   help="symlink the given checkouts into empty submodule directories of atalla-inference")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if (args.model is None) == (args.weights is None):
        p.error("give exactly one of --model or --weights")

    paths: dict = {}
    for name, (d, _) in REPOS.items():
        v = getattr(args, f"{name}_root")
        if v is None and args.stack_root is not None:
            v = args.stack_root / d
        paths[name] = v.resolve() if v is not None else None
    missing = [n for n in ("atalla_inference", "atalla_kernels", "compiler", "functional_sim", "atalla_sim")
               if paths[n] is None or not paths[n].is_dir()]
    if missing:
        p.error("missing checkouts: " + ", ".join(missing))

    notes: list[str] = []
    problems = prepare_stack(paths, args.link_submodules) if not args.dry_run else []
    repos = {name: repo_info(path) for name, path in paths.items()}
    repos["atalla_models"] = repo_info(REPO_ROOT)
    pins = pinned_gitlinks(paths["atalla_inference"])
    for name, (_, sub) in REPOS.items():
        if sub and sub in pins:
            repos[name]["pinned_by_atalla_inference"] = pins[sub]
            repos[name]["matches_pin"] = repos[name].get("sha") == pins[sub]
            if repos[name].get("sha") and not repos[name]["matches_pin"]:
                notes.append(f"{name} at {repos[name]['sha'][:8]} differs from atalla-inference's pin {pins[sub][:8]}")
    expected = VERIFIED_SET_2026_11_29 if args.expect != "none" else {}
    for name, want in expected.items():
        sha = repos.get(name, {}).get("sha")
        if name == "datasets" and sha is None:
            continue                                  # only needed for training
        repos[name]["expected_sha_prefix"] = want
        if not (sha or "").startswith(want):
            problems.append(f"{name}: expected {want}, found {sha}")
    for name, info in repos.items():
        if info.get("dirty"):
            notes.append(f"{name} checkout has uncommitted changes to tracked files")
    if problems and not args.dry_run:
        if not args.allow_sha_mismatch:
            print("refusing to run:\n  " + "\n  ".join(problems), file=sys.stderr)
            return 2
        notes += ["ALLOWED MISMATCH: " + x for x in problems]

    def in_inference(v):
        q = Path(v)
        return q if q.is_absolute() else paths["atalla_inference"] / q

    if args.model:
        model, default_tag = args.model, ("scale%g" % args.scale if args.model != "basic" else "default")
    else:
        model, default_tag = "alexnet_small_checkpoint", Path(args.weights).stem + "-" + Path(args.image).stem
    tag = args.tag or default_tag
    stamp = _dt.datetime.now(_dt.timezone.utc)
    if args.run_dir:
        run_dir = Path(args.run_dir).resolve()
        run_id = run_dir.name
    else:
        run_id = f"{model}__{tag}__{stamp.strftime('%Y%m%d-%H%M')}"
        run_dir = Path(args.out_root).resolve() / run_id
    work_dir = Path(args.work_root).resolve() / run_id

    cmd = [args.python, str(HERE / "sb_stack_runner.py"),
           "--inference-root", str(paths["atalla_inference"]),
           "--sim-root", str(paths["atalla_sim"]),
           "--functional-root", str(paths["functional_sim"]),
           "--seed", str(args.seed), "--atol", str(args.atol), "--rtol", str(args.rtol),
           "--limit", str(args.limit), "--backends", args.backends,
           "--work-dir", str(work_dir), "--raw-dir", str(run_dir / "raw")]
    if args.model:
        cmd += ["--model", args.model, "--scale", str(args.scale)]
    else:
        cmd += ["--weights", str(in_inference(args.weights)), "--image", str(in_inference(args.image))]
    if args.dump_tensors:
        cmd += ["--dump-tensors"]

    if args.dry_run:
        print("cmd:", " ".join(shlex.quote(c) for c in cmd))
        print("run_dir:", run_dir)
        print("work_dir:", work_dir)
        for name, info in repos.items():
            print(f"  {name}: {info.get('short_sha')} {info.get('path')}")
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run.log"
    t0 = time.time()
    with open(log_path, "wb") as lf:
        lf.write(("$ " + " ".join(shlex.quote(c) for c in cmd) + "\n").encode())
        lf.flush()
        rc = subprocess.run(cmd, cwd=str(paths["atalla_inference"]), stdout=lf,
                            stderr=subprocess.STDOUT).returncode
    elapsed = time.time() - t0

    meta_p = run_dir / "raw" / "sb_runner_meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {}
    weights_rel = image_rel = None
    if args.weights:
        weights_rel, image_rel = args.weights, args.image
    flags = f"backends={args.backends} atol={args.atol} rtol={args.rtol}"
    if args.weights:
        flags += f" weights={weights_rel} image={image_rel}"
    config = {
        "run_id": run_id,
        "model": model,
        "model_class": meta.get("model_class"),
        "tag": tag,
        "scale": meta.get("checkpoint_scale", args.scale if args.model else None),
        "seed": args.seed if args.model else None,
        "flags": flags,
        "weights": weights_rel,
        "image": image_rel,
        "mode": "atalla-inference ELF on functional sim + atalla-sim"
        if set(args.backends.split(",")) >= {"cycle-accurate", "functional"}
        else "atalla-inference ELF, backends: " + args.backends,
        "command": " ".join(shlex.quote(c) for c in cmd),
        "harness_command": " ".join(shlex.quote(c) for c in [sys.executable, *sys.argv]),
        "cwd": str(paths["atalla_inference"]),
        "returncode": rc,
        "elapsed_s": round(elapsed, 3),
        "timestamp_utc": stamp.isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "versions": meta.get("versions"),
        "repos": repos,
        "expected_set": args.expect,
        "work_dir": str(work_dir),
        "notes": notes,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    summary = sb_ingest.summarize(run_dir / "raw", config)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    sb_ingest.write_layers_csv(summary, run_dir / "layers.csv")

    acc = summary["inference_stack"]["accuracy"]
    print(f"run_dir: {run_dir}")
    print(f"returncode={rc} elapsed={elapsed:.1f}s strict_pass={summary['strict_pass']} "
          f"cycles={summary['cycles']} stalls={summary['stalls']} dyn_pkts={summary['dyn_packets']} "
          f"retired={summary['retired_instructions']} layers={acc['layers_passed']}/{acc['layers_total']} "
          f"final_cosine={summary['final_cosine']} "
          f"bit_exact_fsim_vs_atalla_sim={acc['bit_exact_functional_vs_cycle_all_layers']}")
    for n in summary["notes"]:
        print("note:", n)
    return rc


if __name__ == "__main__":
    sys.exit(main())
