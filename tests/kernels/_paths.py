"""Shared path resolution for the standalone kernel tests.

Resolution order (first hit wins):

* ``ATALLA_COMPILER_PATH`` -> aihw-ppci-compiler checkout (must contain ``atalla_cc``)
* ``ATALLA_SIM_PATH``      -> functional_sim checkout (must contain ``build_compiler.py`` / ``run.py``)
* otherwise the in-repo submodules: ``<repo>/aihw-ppci-compiler`` and
  ``<repo>/functional_sim``.
* if a submodule is not initialised, the workspace checkouts next to the repo that
  ``codegen/c_emitter.py`` also accepts: ``<repo>/../aihw-ppci-compiler`` and
  ``<repo>/../atalla-functional-sim`` or ``<repo>/../functional_sim`` (the layout the
  standalone kernel tests were first written for).
* for the simulator only, as a last resort, the copy nested in whichever compiler
  checkout was resolved above (``<compiler>/functional_sim``).  The compiler is not
  consulted for the simulator before that point.

``<repo>`` is the atalla-models checkout that contains this ``tests/`` directory.
The generators under test are imported from ``<repo>/atalla-graph/kernels``.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _env_path(var: str):
    value = os.environ.get(var)
    return Path(value).expanduser().resolve() if value else None


def compiler_root() -> Path:
    p = _env_path("ATALLA_COMPILER_PATH")
    if p is None:
        p = REPO_ROOT / "aihw-ppci-compiler"
        if not (p / "atalla_cc").exists() and (REPO_ROOT.parent / "aihw-ppci-compiler" / "atalla_cc").exists():
            p = REPO_ROOT.parent / "aihw-ppci-compiler"
    if not (p / "atalla_cc").exists():
        raise FileNotFoundError(
            f"atalla_cc not found under {p}; set ATALLA_COMPILER_PATH or run "
            "`git submodule update --init` in the atalla-models checkout"
        )
    return p


def sim_root() -> Path:
    p = _env_path("ATALLA_SIM_PATH")
    if p is None:
        candidates = (REPO_ROOT / "functional_sim", REPO_ROOT.parent / "atalla-functional-sim",
                      REPO_ROOT.parent / "functional_sim")
        p = next((c for c in candidates if (c / "build_compiler.py").exists()), None)
        if p is None:
            # Last resort: the copy nested in the compiler checkout.  The compiler is
            # looked up only here, so a missing compiler cannot hide a simulator found above.
            try:
                p = compiler_root() / "functional_sim"
            except FileNotFoundError:
                p = candidates[0]
    if not (p / "build_compiler.py").exists():
        raise FileNotFoundError(
            f"functional_sim (build_compiler.py) not found under {p}; set ATALLA_SIM_PATH"
        )
    return p


def models_root() -> Path:
    return REPO_ROOT / "atalla-graph"


REPO_PPCI = compiler_root()
SIM_ROOT = sim_root()
MODELS_ROOT = models_root()
