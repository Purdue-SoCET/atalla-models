"""Where the external checkouts and interpreters are.

Resolution order per key: environment variable > config file > discovery > None.
The config file is the first of: ``--config FILE``, ``$ATALLA_BENCH_CONFIG``,
``bench/harness.local.toml``. Relative paths in the file resolve against the
file's directory; ``~`` expands. ``Config.sources`` keeps where each value came
from so ``doctor`` can print it.
"""
from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_CONFIG = REPO_ROOT / "bench" / "harness.local.toml"

# key -> (env var or None, is a path)
KEYS: dict[str, tuple[str | None, bool]] = {
    "python.default": ("ATALLA_PYTHON", True),
    "python.elf": ("ATALLA_ELF_PYTHON", True),
    "python.cycle": ("ATALLA_CYCLE_PYTHON", True),
    "checkouts.atalla_inference": ("ATALLA_INFERENCE_ROOT", True),
    "checkouts.atalla_sim": ("ATALLA_SIM_ROOT", True),
    "checkouts.rtl": ("ATALLA_RTL_ROOT", True),
    "checkouts.mlir": ("ATALLA_MLIR_ROOT", True),
    "checkouts.compiler": ("ATALLA_COMPILER_PATH", True),
    "checkouts.functional_sim": ("ATALLA_SIM_PATH", True),
    "rtl.docker_image": ("ATALLA_RTL_IMAGE", False),
    "rtl.binary": (None, False),
}
DEFAULT_RTL_IMAGE = "verilator/verilator:v5.028"
DEFAULT_RTL_BINARY = "obj_dir/system_vl/obj/Vsystem_tb"


def default_runner(cmd, timeout: float = 30.0, env=None, cwd=None) -> tuple[int, str]:
    """Run a probe command; (returncode, stdout+stderr). 127 when it cannot start."""
    try:
        r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=timeout,
                           env=env, cwd=cwd)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout:g} s"
    except OSError as e:
        return 127, str(e)


@dataclass
class Config:
    values: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)
    config_file: Path | None = None
    repo_root: Path = REPO_ROOT
    runner: Callable = default_runner
    cache: dict = field(default_factory=dict)      # probe results, per Config instance

    def get(self, key: str):
        return self.values.get(key)

    def path(self, key: str) -> Path | None:
        v = self.values.get(key)
        return Path(v) if v else None

    def source(self, key: str) -> str:
        return self.sources.get(key, "unset")


def _parse_toml(text: str) -> dict:
    try:
        import tomllib
        return tomllib.loads(text)
    except ModuleNotFoundError:                  # Python < 3.11: sections + key = "string"
        out: dict = {}
        cur = out
        for raw in text.splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                cur = out.setdefault(line[1:-1].strip(), {})
            elif "=" in line:
                k, v = line.split("=", 1)
                cur[k.strip()] = v.strip().strip('"').strip("'")
        return out


def _nonempty_dir(p: Path) -> bool:
    try:
        return p.is_dir() and any(p.iterdir())
    except OSError:
        return False


def find_config_file(explicit=None, env: Mapping[str, str] | None = None) -> Path | None:
    env = os.environ if env is None else env
    if explicit:
        return Path(explicit).expanduser()
    if env.get("ATALLA_BENCH_CONFIG"):
        return Path(env["ATALLA_BENCH_CONFIG"]).expanduser()
    return LOCAL_CONFIG if LOCAL_CONFIG.is_file() else None


def load(config_file=None, env: Mapping[str, str] | None = None, repo_root: Path | None = None,
         runner: Callable | None = None) -> Config:
    env = os.environ if env is None else env
    repo = Path(repo_root) if repo_root else REPO_ROOT
    cfg_path = find_config_file(config_file, env)
    file_vals: dict = {}
    if cfg_path is not None:
        if not cfg_path.exists():
            raise FileNotFoundError(f"config file {cfg_path} does not exist")
        text = cfg_path.read_text() if cfg_path.is_file() else ""     # /dev/null = empty config
        for section, body in _parse_toml(text).items():
            if isinstance(body, dict):
                for k, v in body.items():
                    file_vals[f"{section}.{k}"] = v
    base = cfg_path.parent if cfg_path is not None else repo

    values: dict = {}
    sources: dict = {}

    def norm(key, v, rel_to: Path):
        if v is None or v == "":
            return None
        if not KEYS[key][1]:
            return str(v)
        p = Path(str(v)).expanduser()
        return str(p if p.is_absolute() else (rel_to / p))

    for key, (envvar, _) in KEYS.items():
        if envvar and env.get(envvar):
            values[key], sources[key] = norm(key, env[envvar], Path.cwd()), f"env {envvar}"
        elif file_vals.get(key) not in (None, ""):
            values[key], sources[key] = norm(key, file_vals[key], base), f"config file {cfg_path.name}"

    def discover(key, value, how="discovery"):
        if key not in values and value is not None:
            values[key], sources[key] = str(value), how

    discover("python.default", sys.executable, "discovery (the running interpreter)")
    for k in ("python.elf", "python.cycle"):
        discover(k, values["python.default"], "discovery (python.default)")
    inf = repo.parent / "atalla-inference"
    discover("checkouts.atalla_inference", inf if inf.is_dir() else None)
    inf_now = Path(values["checkouts.atalla_inference"]) if values.get("checkouts.atalla_inference") else None
    if inf_now is not None and _nonempty_dir(inf_now / "atalla-sim"):
        discover("checkouts.atalla_sim", inf_now / "atalla-sim", "discovery (atalla-inference's atalla-sim)")
    sim = repo.parent / "atalla-sim"
    discover("checkouts.atalla_sim", sim if sim.is_dir() else None)
    rtl = repo.parent / "atalla"
    discover("checkouts.rtl", rtl if rtl.is_dir() else None)
    mlir = repo.parent / "atalla-graph"
    discover("checkouts.mlir", mlir if (mlir / "scripts" / "atalla-run.sh").is_file() else None)
    comp = repo / "aihw-ppci-compiler"
    discover("checkouts.compiler", comp if _nonempty_dir(comp) else None, "discovery (submodule)")
    fsim = repo / "functional_sim"
    discover("checkouts.functional_sim", fsim if _nonempty_dir(fsim) else None, "discovery (submodule)")
    discover("rtl.docker_image", DEFAULT_RTL_IMAGE, "default")
    discover("rtl.binary", DEFAULT_RTL_BINARY, "default")
    for key in KEYS:
        values.setdefault(key, None)
        sources.setdefault(key, "unset")
    return Config(values=values, sources=sources, config_file=cfg_path, repo_root=repo,
                  runner=runner or default_runner)


def fx_env(cfg: Config, base: Mapping[str, str] | None = None) -> dict:
    """Child environment for the FX engine: the configured compiler and functional sim."""
    env = dict(os.environ if base is None else base)
    if cfg.get("checkouts.compiler"):
        env["ATALLA_COMPILER_PATH"] = cfg.get("checkouts.compiler")
    if cfg.get("checkouts.functional_sim"):
        env["ATALLA_SIM_PATH"] = cfg.get("checkouts.functional_sim")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env
