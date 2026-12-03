"""The model registry: one list of model names and what each path can take.

FX models are the ``--model`` choices of ``atalla-graph/run_graph.py`` (a unit
test keeps this tuple equal to a scan of that file). ELF models are read at run
time from the configured atalla-inference checkout (``MODEL_NAMES`` in its
``atalla-graph/run_schedule.py``, parsed with ``ast``, never imported). The
MLIR path has one fixture entry and otherwise takes ``--mlir-file``.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

FX_MODELS = ("basic", "alexnet_small", "layernorm_smoke", "vit_micro",
             "gpt2_mlp", "gpt2_attn", "gpt2_block")

# size parameters run_graph.py honours per model (besides --seed)
SIZE_PARAMS = {
    "basic": (),
    "alexnet_small": ("scale",),
    "layernorm_smoke": (),
    "vit_micro": ("tokens", "dim", "hidden"),
    "gpt2_mlp": ("tokens", "dim", "hidden"),
    "gpt2_attn": ("tokens", "dim"),
    "gpt2_block": ("tokens", "dim", "hidden", "blocks"),
}

# The names atalla-inference can build when it is on feat/transformer-blocks.
ELF_MODELS_ALL = FX_MODELS
ELF_MODELS_MAIN = ("basic", "alexnet_small")

# MLIR text that ships with the MLIR repo, relative to its root.
MLIR_FIXTURES = {
    "mlp_pytorch_fixture": {
        "file": "tests/fixtures/pytorch_mlp.linalg.mlir",
        "inputs": "tests/fixtures/mlp.sample.inputs.json",
        "expected": "tests/fixtures/mlp.sample.golden.json",
        "description": "4-8-3 MLP, PyTorch Linalg fixture with sample inputs and golden outputs",
    },
}

ALL_MODELS = FX_MODELS + tuple(MLIR_FIXTURES)


def scan_run_graph_models(repo_root: Path) -> list[str]:
    """``--model`` choices of run_graph.py by source scan (no import)."""
    src = (Path(repo_root) / "atalla-graph" / "run_graph.py").read_text(errors="replace")
    m = re.search(r'add_argument\(\s*"--model".*?choices\s*=\s*\[(.*?)\]', src, re.S)
    return re.findall(r'"([A-Za-z0-9_]+)"', m.group(1)) if m else []


def parse_model_names(run_schedule_py: Path) -> tuple[str, ...] | None:
    """``MODEL_NAMES = (...)`` of an atalla-inference run_schedule.py, or None."""
    try:
        tree = ast.parse(Path(run_schedule_py).read_text(errors="replace"))
    except (OSError, SyntaxError):
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "MODEL_NAMES" for t in node.targets):
            try:
                value = ast.literal_eval(node.value)
            except ValueError:
                return None
            return tuple(str(v) for v in value)
    return None


def elf_models(cfg) -> tuple[str, ...] | None:
    """Models the configured atalla-inference checkout lists, or None without one."""
    root = cfg.path("checkouts.atalla_inference")
    if root is None:
        return None
    return parse_model_names(root / "atalla-graph" / "run_schedule.py")
