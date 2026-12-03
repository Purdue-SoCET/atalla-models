#!/usr/bin/env python
"""Unified Atalla benchmark command.

Run a model through a graph-compilation path (fx, elf, mlir) onto one or more
simulators (fsim = functional simulator, cycle = atalla-sim, rtl = Verilator
testbench), and track / compare / verify the results. docs/HARNESS.md has the
support matrix; `matrix` and `doctor` print what works on this machine.

    bench/atalla_bench.py doctor
    bench/atalla_bench.py matrix --model basic
    bench/atalla_bench.py run --model basic --path fx --targets fsim
    bench/atalla_bench.py run --model basic --path elf --targets fsim,cycle,rtl --cross-check
    bench/atalla_bench.py list runs --model basic
    bench/atalla_bench.py compare <group id>
    bench/atalla_bench.py verify <group id> --targets

A combination that cannot run is reported as unsupported with the reason; it is
never replaced by another simulator.

Exit codes of ``run`` (first match wins): 2 usage error, 5 the build or a leg failed
to execute, 1 an output check or a requested cross-check failed, 3 a requested target
is unsupported or unavailable, 4 a requested cross-check compared nothing, 0 otherwise.
``verify``: 2 usage error (unknown pair, pairs on a single leg), 1 a check failed,
4 nothing was (or a requested pair could not be) re-evaluated or a leg of the group
failed, 0 otherwise. ``compare``: 1 a pair differs, 4 with --strict when a pair
is not comparable, 0 otherwise.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench import harness  # noqa: E402,F401  (registers the adapters)
from bench.harness import adapters, config as hconfig, doctor, matrix, models, orchestrator, util  # noqa: E402

# docs/baselines, or $ATALLA_BENCH_OUT_ROOT (the workbench reads the same variable)
DEFAULT_OUT_ROOT = Path(os.environ["ATALLA_BENCH_OUT_ROOT"]).expanduser() \
    if os.environ.get("ATALLA_BENCH_OUT_ROOT") else REPO_ROOT / "docs" / "baselines"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="atalla_bench.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="config file (default: $ATALLA_BENCH_CONFIG, "
                                                  "else bench/harness.local.toml)")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="run one model on one path onto one or more targets")
    r.add_argument("--model", required=True)
    r.add_argument("--scale", type=float, default=None)
    r.add_argument("--seed", type=int, default=None)
    for k in ("tokens", "dim", "hidden", "blocks"):
        r.add_argument(f"--{k}", type=int, default=None)
    r.add_argument("--path", required=True, choices=("fx", "elf", "mlir"))
    r.add_argument("--targets", default="fsim", help="comma list of fsim,cycle,rtl, or all (default fsim)")
    r.add_argument("--cross-check", nargs="?", const="", default=None, metavar="PAIRS",
                   help="opt-in. PAIRS from fsim-cycle,cycle-rtl,fsim-rtl; the bare flag means every "
                        "pair among the requested targets")
    r.add_argument("--tag", default="default")
    r.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    r.add_argument("--group-id", default=None)
    r.add_argument("--atol", type=float, default=0.01)
    r.add_argument("--rtol", type=float, default=0.03)
    r.add_argument("--limit", type=int, default=20_000_000, help="cycle / packet limit per program")
    r.add_argument("--rtl-timeout", type=int, default=20_000_000, help="RTL testbench +timeout (cycles)")
    r.add_argument("--wall-timeout", type=float, default=7200.0, metavar="SECONDS",
                   help="time budget of the whole group (build and every leg); a command still "
                        "running then is killed and its leg is failed. Counted on the monotonic clock: "
                        "time the machine spends suspended may not count. 0 = no limit (default 7200)")
    g = r.add_mutually_exclusive_group()
    g.add_argument("--strict", dest="strict", action="store_const", const=True, default=None,
                   help="fx: pass --strict-end to run_graph.py")
    g.add_argument("--relaxed", dest="strict", action="store_const", const=False,
                   help="fx: pass --relaxed-end to run_graph.py")
    r.add_argument("--env", action="append", default=[], metavar="K=V", help="fx: environment for run_graph.py")
    r.add_argument("--fx-args", default="", help="fx: extra run_graph.py arguments (use --flag=value forms)")
    r.add_argument("--overrides", default=None, help="fx: plan overrides JSON file")
    r.add_argument("--mlir-file", default=None)
    r.add_argument("--mlir-inputs", default=None)
    r.add_argument("--mlir-expected", default=None)
    r.add_argument("--mlir-kernels", choices=("accel", "scalar"), default="accel")
    r.add_argument("--allow-unsupported", action="store_true",
                   help="exit 0 instead of 3 when a requested target is unsupported or unavailable, and "
                        "instead of 4 when a requested cross-check compared nothing (both stay recorded)")
    r.add_argument("--progress-jsonl", default=None, help="append group progress events to this file")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--quiet", action="store_true")
    r.add_argument("--json", action="store_true", help="print group.json instead of the text lines")

    c = sub.add_parser("compare", help="compare the legs of a group, or several runs side by side")
    c.add_argument("runs", nargs="+", metavar="RUN", help="leg id, group id or directory")
    c.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    c.add_argument("--json", action="store_true")
    c.add_argument("--strict", action="store_true", help="exit 4 when a pair is not comparable")

    v = sub.add_parser("verify", help="re-evaluate the checks of a run from its stored tensors")
    v.add_argument("run", metavar="RUN", help="leg id, group id or directory")
    v.add_argument("--targets", action="store_true", help="also cross-check every pair of legs in the group")
    v.add_argument("--pair", action="append", default=[], metavar="A-B", help="cross-check this pair (repeatable)")
    v.add_argument("--atol", type=float, default=None)
    v.add_argument("--rtol", type=float, default=None)
    v.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    v.add_argument("--json", action="store_true")

    m = sub.add_parser("matrix", help="support matrix: model x path x target, and what is available here")
    m.add_argument("--model", default=None)
    m.add_argument("--path", default=None, choices=("fx", "elf", "mlir"))
    m.add_argument("--json", action="store_true")

    ls = sub.add_parser("list", help="list runs and groups under the out-root, newest first")
    ls.add_argument("what", nargs="?", default="runs", choices=("runs",))
    ls.add_argument("--model", default=None)
    ls.add_argument("--path", default=None, choices=("fx", "elf", "mlir"))
    ls.add_argument("--target", default=None, choices=("fsim", "cycle", "rtl"))
    ls.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    ls.add_argument("--json", action="store_true")

    d = sub.add_parser("doctor", help="probe this machine: tools, checkouts, usable combinations")
    d.add_argument("--json", action="store_true")
    return p


def cmd_run(a, cfg, argv=None) -> int:
    targets = orchestrator.parse_targets(a.targets)
    pairs = orchestrator.parse_pairs(a.cross_check, targets)
    env = {}
    for kv in a.env:
        if "=" not in kv:
            raise orchestrator.UsageError(f"--env {kv!r} is not KEY=VALUE")
        k, v = kv.split("=", 1)
        env[k] = v
    spec = adapters.RunSpec(
        model=a.model, path=a.path, targets=targets, scale=a.scale, seed=a.seed, tokens=a.tokens,
        dim=a.dim, hidden=a.hidden, blocks=a.blocks, tag=a.tag, atol=a.atol, rtol=a.rtol, limit=a.limit,
        rtl_timeout_cycles=a.rtl_timeout, strict=a.strict, env=env,
        fx_args=tuple(shlex.split(a.fx_args)), overrides=Path(a.overrides).resolve() if a.overrides else None,
        mlir_file=Path(a.mlir_file).resolve() if a.mlir_file else None,
        mlir_inputs=Path(a.mlir_inputs).resolve() if a.mlir_inputs else None,
        mlir_expected=Path(a.mlir_expected).resolve() if a.mlir_expected else None,
        mlir_kernels=a.mlir_kernels, wall_timeout_s=a.wall_timeout if a.wall_timeout and a.wall_timeout > 0 else None)
    orchestrator.check_names(spec, a.group_id)
    if not matrix.known_model(spec):
        raise orchestrator.UsageError(
            f"unknown model {a.model!r}; choose from {', '.join(models.ALL_MODELS)} "
            "(or give MLIR text with --path mlir --mlir-file FILE)")
    quiet = a.quiet or a.json
    code, group = orchestrator.run_group(
        spec, cfg, out_root=Path(a.out_root).resolve(), group_id=a.group_id, pairs=pairs,
        allow_unsupported=a.allow_unsupported, progress_jsonl=a.progress_jsonl, dry_run=a.dry_run,
        command=util.portable_command([Path(sys.argv[0]).name, *(sys.argv[1:] if argv is None else argv)],
                                      (cfg.repo_root,)),
        # flushed: the lines are progress (a leg can take minutes), also when stdout is a file or a pipe
        echo=(lambda *_: None) if quiet else (lambda *a: print(*a, flush=True)))
    if a.json:
        print(json.dumps(group, indent=2))
    elif not a.quiet and not a.dry_run:
        print(f"group: {Path(a.out_root) / group['group_id']}")
    return code


def cmd_matrix(a, cfg) -> int:
    data = matrix.as_json(cfg, a.model, a.path)
    print(json.dumps(data, indent=2) if a.json else matrix.render(data))
    return 0


def cmd_doctor(a, cfg) -> int:
    rep = doctor.report(cfg)
    print(json.dumps(rep, indent=2) if a.json else doctor.render(rep))
    return 0 if rep["fx_fsim_usable"] else 1


def cmd_list(a, cfg) -> int:
    from bench.harness import listing
    rows = listing.list_runs(Path(a.out_root), model=a.model, path=a.path, target=a.target)
    print(json.dumps(rows, indent=2) if a.json else listing.render(rows))
    return 0


def cmd_compare(a, cfg) -> int:
    from bench.harness import compare
    return compare.main_compare(a.runs, Path(a.out_root), as_json=a.json, strict=a.strict)


def cmd_verify(a, cfg) -> int:
    from bench.harness import verify
    bad = [p for p in a.pair if p not in orchestrator.PAIRS]
    if bad:
        raise orchestrator.UsageError(f"unknown cross-check pair(s) {', '.join(bad)}; choose from "
                                      f"{', '.join(orchestrator.PAIRS)}")
    return verify.main_verify(a.run, Path(a.out_root), all_pairs=a.targets, pairs=a.pair,
                              atol=a.atol, rtol=a.rtol, as_json=a.json)


COMMANDS = {"run": cmd_run, "matrix": cmd_matrix, "doctor": cmd_doctor, "list": cmd_list,
            "compare": cmd_compare, "verify": cmd_verify}


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        cfg = hconfig.load(a.config)
        if a.command == "run":
            return cmd_run(a, cfg, argv)
        return COMMANDS[a.command](a, cfg)
    except (orchestrator.UsageError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return orchestrator.EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
