"""Machine probes shared by ``doctor`` and ``matrix``.

Every probe takes a :class:`~bench.harness.config.Config`; commands go through
``cfg.runner`` so tests can inject a fake. Results are cached on the Config.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import models, util

OK, MISSING, WARN = "OK", "MISSING", "WARN"
RTL_STACK_BASE = 0x1F0000
RTL_STACK_RANGE = "001f0000 00200000"
ELF_SLOTS = ("aihw-ppci-compiler", "atalla-kernels", "atalla-functional-sim")


@dataclass(frozen=True)
class Probe:
    group: str
    name: str
    status: str
    detail: str
    hint: str | None = None
    key: str | None = None


def _nonempty(p: Path) -> bool:
    try:
        return p.is_dir() and any(p.iterdir())
    except OSError:
        return False


def _cached(cfg, key, fn):
    if key not in cfg.cache:
        cfg.cache[key] = fn()
    return cfg.cache[key]


def has_modules(cfg, python: str | None, mods: tuple[str, ...]) -> tuple[bool, str]:
    """(all importable?, detail) checked with importlib.util.find_spec in ``python``."""
    if not python:
        return False, "no interpreter configured"

    def check():
        code = ("import importlib.util,sys;"
                "m=[x for x in sys.argv[1:] if importlib.util.find_spec(x) is None];"
                "print(' '.join(m));sys.exit(1 if m else 0)")
        rc, out = cfg.runner([python, "-c", code, *mods], timeout=30.0)
        if rc == 0:
            return True, "found"
        if rc == 1:
            # the probe prints the names it could not find; if it printed nothing, say which were asked for
            return False, "missing module(s): " + (out.strip() or "one or more of " + ", ".join(mods)
                                                   + " (the probe exited 1 without naming any)")
        return False, f"interpreter did not run (rc {rc}): {out.strip()[:120]}"
    return _cached(cfg, ("mods", python, mods), check)


def _file(group, name, path: Path | None, hint, key=None, what="file") -> Probe:
    if path is None:
        return Probe(group, name, MISSING, "not configured", hint, key)
    ok = path.is_file() if what == "file" else _nonempty(path)
    return Probe(group, name, OK if ok else MISSING,
                 "found" if ok else f"not found: {path.name}" if what == "file" else f"empty or absent: {path.name}/",
                 None if ok else hint, key)


def _mods(cfg, group, key, mods, hint) -> Probe:
    py = cfg.get(key)
    ok, detail = has_modules(cfg, py, mods)
    return Probe(group, f"{'+'.join(mods)} in {key}", OK if ok else MISSING, detail,
                 None if ok else hint, key)


def _probe_failure(what: str, rc: int, output: str, unknown: str, failed: str) -> str:
    """What a failed probe command does and does not show. A timeout (rc 124 from the
    runner) proves nothing either way, so it is not reported as a fact about the thing
    probed; any other code is reported with the code and the first line of the output."""
    if rc == 124:
        return f"`{what}` timed out after 10 s ({unknown})"
    first = next((l.strip() for l in (output or "").splitlines() if l.strip()), "no output")
    return f"{failed} (rc {rc}): {first[:160]}"


# --------------------------------------------------------------------------- #
def probe_fx(cfg) -> list[Probe]:
    def run():
        g = "fx"
        comp, fsim = cfg.path("checkouts.compiler"), cfg.path("checkouts.functional_sim")
        comp_ok = comp is not None and ((comp / "ppci").is_dir() or (comp / "atalla_cc").exists())
        fsim_ok = fsim is not None and (fsim / "src").is_dir()
        return [
            _file(g, "atalla-graph/run_graph.py", cfg.repo_root / "atalla-graph" / "run_graph.py",
                  "this checkout is incomplete"),
            Probe(g, "AtallaC compiler (checkouts.compiler)", OK if comp_ok else MISSING,
                  "found" if comp_ok else "no ppci/ or atalla_cc there" if comp else
                  "not configured and the aihw-ppci-compiler submodule directory is empty",
                  None if comp_ok else "git submodule update --init, or set ATALLA_COMPILER_PATH / "
                  "checkouts.compiler", "checkouts.compiler"),
            Probe(g, "functional simulator (checkouts.functional_sim)", OK if fsim_ok else MISSING,
                  "found" if fsim_ok else "no src/ there" if fsim else
                  "not configured and the functional_sim submodule directory is empty",
                  None if fsim_ok else "git submodule update --init, or set ATALLA_SIM_PATH / "
                  "checkouts.functional_sim", "checkouts.functional_sim"),
            _mods(cfg, g, "python.default", ("torch", "numpy"),
                  "use an interpreter with torch and numpy (ATALLA_PYTHON / python.default)"),
        ]
    return _cached(cfg, "fx", run)


def probe_elf(cfg) -> list[Probe]:
    def run():
        g, key = "elf", "checkouts.atalla_inference"
        root = cfg.path(key)
        hint = "set ATALLA_INFERENCE_ROOT / checkouts.atalla_inference to an atalla-inference checkout"
        out = [_file(g, "atalla-inference build_model.py", root / "build_model.py" if root else None, hint, key),
               _file(g, "atalla-inference verify_model.py", root / "verify_model.py" if root else None, hint, key)]
        for slot in ELF_SLOTS:
            out.append(_file(g, f"atalla-inference/{slot}", root / slot if root else None,
                             f"run `git submodule update --init {slot}` inside atalla-inference "
                             "(the harness does not populate it)", key, what="dir"))
        sim = cfg.path("checkouts.atalla_sim")
        out.append(_file(g, "atalla-sim ELF loader (src/scheduler/elf.py)",
                         sim / "src" / "scheduler" / "elf.py" if sim else None,
                         "set ATALLA_SIM_ROOT / checkouts.atalla_sim; the ELF build wrapper imports "
                         "atalla-sim's ELF loader", "checkouts.atalla_sim"))
        out.append(_mods(cfg, g, "python.elf", ("torch", "numpy"),
                         "set ATALLA_ELF_PYTHON / python.elf to an interpreter with torch and numpy"))
        return out
    return _cached(cfg, "elf", run)


def probe_elf_fsim(cfg) -> list[Probe]:
    return _cached(cfg, "elf_fsim", lambda: [_mods(
        cfg, "elf", "python.elf", ("PIL",),
        "inference.py imports train.py, which needs pillow: set ATALLA_ELF_PYTHON / python.elf "
        "to an interpreter that has it")])


def probe_cycle(cfg) -> list[Probe]:
    def run():
        g, key = "cycle", "checkouts.atalla_sim"
        sim = cfg.path(key)
        hint = "set ATALLA_SIM_ROOT / checkouts.atalla_sim to an atalla-sim checkout"
        return [_file(g, "atalla-sim tools/run_kernel.py", sim / "tools" / "run_kernel.py" if sim else None, hint, key),
                _file(g, "atalla-sim src/", sim / "src" if sim else None, hint, key, what="dir"),
                _mods(cfg, g, "python.cycle", ("numpy",),
                      "set ATALLA_CYCLE_PYTHON / python.cycle to an interpreter with numpy")]
    return _cached(cfg, "cycle", run)


def probe_cycle_fx(cfg) -> list[Probe]:
    return [_file("cycle", "cycle_sim/run_in_image.py", cfg.repo_root / "cycle_sim" / "run_in_image.py",
                  "this checkout is incomplete")]


def probe_rtl(cfg) -> list[Probe]:
    def run():
        g, key = "rtl", "checkouts.rtl"
        root, image = cfg.path(key), cfg.get("rtl.docker_image")
        hint = "set ATALLA_RTL_ROOT / checkouts.rtl to an atalla RTL checkout with a built Vsystem_tb"
        out = [_file(g, "tb/elf/elf2mem.py", root / "tb" / "elf" / "elf2mem.py" if root else None, hint, key),
               _file(g, f"prebuilt testbench ({cfg.get('rtl.binary')})",
                     root / cfg.get("rtl.binary") if root else None,
                     "build it in the RTL checkout (Verilator >= 5.028; the harness never builds the RTL)",
                     "rtl.binary")]
        rc0, _ = cfg.runner(["docker", "--version"], timeout=10.0)
        if rc0 != 0:
            out.append(Probe(g, "docker CLI", MISSING, "docker is not on PATH",
                             "install Docker (the RTL target is Docker only in v1)"))
        else:
            out.append(Probe(g, "docker CLI", OK, "found"))
            rc, text = cfg.runner(["docker", "info"], timeout=10.0)
            out.append(Probe(g, "docker daemon", OK if rc == 0 else MISSING,
                             "running" if rc == 0 else
                             _probe_failure("docker info", rc, text, "not known whether the daemon is running",
                                            "the daemon did not answer"),
                             None if rc == 0 else "start Docker, or run doctor again if it is running"))
            if rc == 0:
                rc2, text2 = cfg.runner(["docker", "image", "inspect", image], timeout=10.0)
                out.append(Probe(g, f"docker image {image}", OK if rc2 == 0 else MISSING,
                                 "present" if rc2 == 0 else
                                 _probe_failure("docker image inspect", rc2, text2,
                                                "not known whether the image is present",
                                                "not found or inspect failed"),
                                 None if rc2 == 0 else f"docker pull {image} if it is missing (the harness "
                                 "never pulls); `docker images` shows what is there", "rtl.docker_image"))
        if root is not None:
            script = root / "tb" / "unit" / "memory" / "axi_adapters" / "run_system_verilator.sh"
            try:
                patched = "1 << 22" in script.read_text(errors="replace")
            except OSError:
                patched = False
            if not patched:
                out.append(Probe(g, "4 MB behavioural DDR patch", WARN,
                                 "`1 << 22` not found in run_system_verilator.sh: the build may use "
                                 "the 64 KB memory model",
                                 "rebuild Vsystem_tb with MEM_BYTES = 1 << 22"))
            else:
                out.append(Probe(g, "4 MB behavioural DDR patch", OK, "build script patches MEM_BYTES to 1 << 22"))
        return out
    return _cached(cfg, "rtl", run)


def probe_mlir(cfg) -> list[Probe]:
    def run():
        g, key = "mlir", "checkouts.mlir"
        root = cfg.path(key)
        hint = "set ATALLA_MLIR_ROOT / checkouts.mlir to a built ITaP atalla-graph (MLIR) checkout"
        setup = "run scripts/setup_native.sh in the MLIR checkout"
        binary = None
        if root is not None:
            binary = next((p for p in (root / "install" / "bin" / "atalla-graph",
                                       root / "build" / "bin" / "atalla-graph") if p.is_file()),
                          root / "install" / "bin" / "atalla-graph")
        return [_file(g, "scripts/atalla-run.sh", root / "scripts" / "atalla-run.sh" if root else None, hint, key),
                _file(g, ".venv/bin/python", root / ".venv" / "bin" / "python" if root else None, setup, key),
                _file(g, "atalla-graph binary (install/bin or build/bin)", binary, setup, key),
                _file(g, ".toolchain/", root / ".toolchain" if root else None, setup, key, what="dir")]
    return _cached(cfg, "mlir", run)


def missing_reason(probes: list[Probe]) -> str | None:
    """One sentence naming every MISSING probe, or None when all are OK/WARN."""
    bad = [p for p in probes if p.status == MISSING]
    if not bad:
        return None
    return "; ".join(f"{p.name}: {p.detail}" + (f" ({p.hint})" if p.hint else "") for p in bad)


def warnings(probes: list[Probe]) -> tuple[str, ...]:
    return tuple(f"{p.name}: {p.detail}" for p in probes if p.status == WARN)


def all_probes(cfg) -> list[Probe]:
    return (probe_fx(cfg) + probe_elf(cfg) + probe_elf_fsim(cfg) + probe_cycle(cfg)
            + probe_cycle_fx(cfg) + probe_rtl(cfg) + probe_mlir(cfg))


def checkout_facts(cfg) -> dict:
    """key -> ``{short_sha, branch, dirty}`` of each configured checkout (None when it is not the top
    of a git checkout), so a reader can tell from ``doctor`` which builds the numbers will come from."""
    out = {}
    for key in ("checkouts.compiler", "checkouts.functional_sim", "checkouts.atalla_inference",
                "checkouts.atalla_sim", "checkouts.rtl", "checkouts.mlir"):
        info = util.git_info(cfg.path(key)) if cfg.get(key) else None
        out[key] = None if info is None else {k: info.get(k) for k in ("sha", "short_sha", "branch", "dirty")}
    inf = cfg.path("checkouts.atalla_inference")
    if inf is not None:
        for slot in ELF_SLOTS:
            info = util.git_info(inf / slot)
            out[f"checkouts.atalla_inference/{slot}"] = None if info is None else \
                {k: info.get(k) for k in ("sha", "short_sha", "branch", "dirty")}
    out["this repository"] = (lambda i: None if i is None else {k: i.get(k) for k in ("sha", "short_sha", "branch", "dirty")})(
        util.git_info(cfg.repo_root))
    return out


def report(cfg) -> dict:
    from . import config as _config, matrix
    probes = all_probes(cfg)
    rows = matrix.rows(cfg)
    usable: dict[str, list[str]] = {}
    for r in rows:
        if r["level"] != "unsupported" and r["available"]:
            usable.setdefault(f"{r['path']} -> {r['target']} ({r['level']})", []).append(r["model"])
    elf = models.elf_models(cfg)
    return {
        "config_file": str(cfg.config_file) if cfg.config_file else None,
        "values": {k: {"value": cfg.get(k), "source": cfg.source(k), "env": _config.KEYS[k][0]}
                   for k in _config.KEYS},
        "checkouts": checkout_facts(cfg),
        "probes": [p.__dict__ for p in probes],
        "elf_models_in_checkout": list(elf) if elf is not None else None,
        "usable": usable,
        "fx_fsim_usable": any(k.startswith("fx -> fsim") for k in usable),
        "notes": ["RTL target: Docker only in v1 (no native Verilator runner).",
                  "The cycle simulator is checkouts.atalla_sim. Unset, it is the atalla-sim directory inside "
                  "the atalla-inference checkout (the commit atalla-inference pins), so cycle counts depend "
                  "on that commit: the short SHA above is printed with every cycle number.",
                  "The RTL testbench binary is prebuilt; the RTL checkout's SHA is where it sits, and each "
                  "RTL leg records the binary's own SHA-256."],
    }


def render(rep: dict) -> str:
    out = ["atalla-bench doctor", ""]
    out.append(f"config file: {rep['config_file'] or '(none)'}")
    out.append("")
    out.append("configured values (value  [source]):")
    for k, v in rep["values"].items():
        out.append(f"  {k:<28} {v['value'] or '(unset)'}  [{v['source']}]")
    out.append("")
    out.append("checkout commits (short SHA, branch, uncommitted changes to tracked files):")
    for k, g in (rep.get("checkouts") or {}).items():
        if g is None:
            out.append(f"  {k:<50} (not a git checkout, or unset)")
        else:
            out.append(f"  {k:<50} {g['short_sha']}  {g['branch']}{'  DIRTY' if g['dirty'] else ''}")
    out.append("")
    group = None
    for p in rep["probes"]:
        if p["group"] != group:
            group = p["group"]
            out.append(f"{group}:")
        line = f"  {p['status']:<8}{p['name']}: {p['detail']}"
        out.append(line)
        if p["hint"]:
            out.append(f"          fix: {p['hint']}")
    if rep["elf_models_in_checkout"] is not None:
        out.append("")
        out.append("atalla-inference checkout lists models: " + ", ".join(rep["elf_models_in_checkout"]))
    out.append("")
    out.append("usable on this machine now:")
    if not rep["usable"]:
        out.append("  (nothing)")
    for k, ms in rep["usable"].items():
        out.append(f"  {k}: {', '.join(ms)}")
    for n in rep["notes"]:
        out.append("")
        out.append("note: " + n)
    return "\n".join(out)
