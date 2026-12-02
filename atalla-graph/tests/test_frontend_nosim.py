"""Front-end tests that need torch only: no functional_sim, no compiler, no emulator run.

    python -m pytest atalla-graph/tests/test_frontend_nosim.py -q

The other files in this directory import ``run_graph``, which imports the
functional simulator at module load, so they cannot be collected without the
ITaP-hosted submodules. This file exercises the same front-end stages
(trace -> lower_linear_modules -> ShapeProp -> normalize_ops -> plan_tiles)
through the ``graph`` package directly, so it runs on a plain github.com CI
runner (.github/workflows/tests.yml).
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pytest
import torch
from torch.fx import symbolic_trace
from torch.fx.passes.shape_prop import ShapeProp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from graph.fx_capture import get_node_shape, normalize_ops  # noqa: E402
from graph.lower_modules import lower_linear_modules  # noqa: E402
from graph.tile_planner import plan_tiles  # noqa: E402


def _models():
    from model.alexnet_small import AlexNetSmall
    from model.basic import BasicModule
    from model.gpt2_block import GPT2AttnBlock, GPT2Block, GPT2MLPBlock
    from model.layernorm_smoke import LayerNormSmoke

    # Same constructors and input shapes as run_graph.load_model.
    return {
        "basic": (lambda: BasicModule(dim=32, depth=2), (1, 32)),
        "alexnet_small": (lambda: AlexNetSmall(scale=0.01, num_classes=10), (1, 3, 32, 32)),
        "layernorm_smoke": (lambda: LayerNormSmoke(dim=32), (1, 32)),
        "gpt2_mlp": (lambda: GPT2MLPBlock(n_tokens=32, dim=32, hidden=128), (32, 32)),
        "gpt2_attn": (lambda: GPT2AttnBlock(n_tokens=32, dim=32), (32, 32)),
        "gpt2_block": (lambda: GPT2Block(n_tokens=32, dim=32, hidden=128), (32, 32)),
    }


NAMES = ["basic", "alexnet_small", "layernorm_smoke", "gpt2_mlp", "gpt2_attn", "gpt2_block"]


def _front_end(name: str):
    torch.manual_seed(42)
    ctor, shape = _models()[name]
    model = ctor().eval()
    x = torch.randn(*shape)
    gm = lower_linear_modules(symbolic_trace(model))
    ShapeProp(gm).propagate(x)
    gm = plan_tiles(normalize_ops(gm))
    return model, x, gm


@pytest.mark.parametrize("name", NAMES)
def test_lowered_graph_matches_module(name):
    """Lowering nn.Linear to transpose + matmul + add must not change the function."""
    model, x, gm = _front_end(name)
    with torch.no_grad():
        ref, got = model(x), gm(x)
    assert got.shape == ref.shape
    assert torch.allclose(got, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("name", NAMES)
def test_every_call_node_has_op_and_shape(name):
    _, _, gm = _front_end(name)
    calls = [n for n in gm.graph.nodes if n.op in ("call_function", "call_method", "call_module")]
    assert calls
    for n in calls:
        assert n.meta.get("atalla_op"), f"{name}: {n.name} has no atalla_op"
        assert get_node_shape(n) is not None, f"{name}: {n.name} has no shape"
    assert not any(n.op == "call_module" and isinstance(gm.get_submodule(n.target), torch.nn.Linear)
                   for n in calls), "nn.Linear should have been lowered"


def test_expected_op_mix():
    ops = {name: Counter(n.meta.get("atalla_op") for n in _front_end(name)[2].graph.nodes
                         if n.meta.get("atalla_op")) for name in ("basic", "alexnet_small", "gpt2_block")}
    assert ops["basic"]["matmul"] >= 2 and ops["basic"]["relu"] >= 1 and ops["basic"]["add"] >= 2
    assert ops["alexnet_small"]["conv"] == 5 and ops["alexnet_small"]["maxpool"] == 3
    assert ops["gpt2_block"]["layernorm"] == 2 and ops["gpt2_block"]["softmax"] == 1
    assert ops["gpt2_block"]["gelu"] == 1


def _plan(model, shape):
    torch.manual_seed(0)
    gm = symbolic_trace(model.bfloat16().eval())
    gm = lower_linear_modules(gm)
    ShapeProp(gm).propagate(torch.randn(*shape).bfloat16())
    return plan_tiles(normalize_ops(gm))


def test_softmax_planner_by_row_length():
    """Rows up to 1024 on the last axis are planned for the simulator (wide-row kernel)."""
    from model.gpt2_block import GPT2AttnBlock

    for tokens, on_sim in ((32, True), (64, True), (128, True)):
        gm = _plan(GPT2AttnBlock(n_tokens=tokens, dim=32), (tokens, 32))
        sm = [n for n in gm.graph.nodes if n.meta.get("atalla_op") == "softmax"]
        assert len(sm) == 1
        p = sm[0].meta["tile_config"].params
        assert p["row_len"] == tokens and p["num_rows"] == tokens
        assert p["use_numpy"] is (not on_sim)

    class Wide(torch.nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.dim = dim

        def forward(self, x):
            return torch.softmax(x, dim=self.dim)

    too_long = [n for n in _plan(Wide(-1), (2, 1056)).graph.nodes if n.meta.get("atalla_op") == "softmax"][0]
    assert too_long.meta["tile_config"].params["use_numpy"] is True
    assert "1024" in too_long.meta["tile_config"].params["numpy_reason"]
    first_axis = [n for n in _plan(Wide(0), (64, 4)).graph.nodes if n.meta.get("atalla_op") == "softmax"][0]
    assert first_axis.meta["tile_config"].params["use_numpy"] is True


def test_gpt2_stack_and_sized_models_plan():
    from model.gpt2_block import GPT2Stack
    from model.vit_micro import ViTMicro

    gm = _plan(GPT2Stack(n_blocks=2, n_tokens=64, dim=64), (64, 64))
    ops = Counter(n.meta.get("atalla_op") for n in gm.graph.nodes if n.meta.get("atalla_op"))
    assert ops["layernorm"] == 4 and ops["softmax"] == 2 and ops["gelu"] == 2
    mm = [n.meta["tile_config"].params for n in gm.graph.nodes if n.meta.get("atalla_op") == "matmul"]
    assert {(p["M"], p["N"], p["K"]) for p in mm} == {(64, 64, 64), (64, 256, 64), (64, 64, 256)}

    gm = _plan(ViTMicro(dim=64, n_tokens=128), (1, 128, 64))
    ln = [n.meta["tile_config"].params for n in gm.graph.nodes if n.meta.get("atalla_op") == "layernorm"]
    assert [(p["M"], p["D"], p["use_numpy"]) for p in ln] == [(128, 64, False)] * 2


@pytest.mark.parametrize("form", ["module", "functional_flag", "functional_with_indices"])
def test_maxpool_with_indices_is_rejected_by_generated_planner(form):
    """Default (generated-kernel) mode: the tiled max-pool returns values only, so a
    pool that asks for indices must be refused, not planned as a plain max-pool."""
    import torch.nn.functional as F

    class Functional(torch.nn.Module):
        def forward(self, x):
            if form == "functional_flag":
                return F.max_pool2d(x, 2, return_indices=True)
            return F.max_pool2d_with_indices(x, 2)

    model = torch.nn.Sequential(torch.nn.MaxPool2d(2, return_indices=True)) if form == "module" else Functional()
    with pytest.raises(NotImplementedError, match="return_indices"):
        _plan(model, (1, 1, 4, 4))

    # A values-only pool of the same shape is still planned.
    gm = _plan(torch.nn.Sequential(torch.nn.MaxPool2d(2)), (1, 1, 4, 4))
    pools = [n for n in gm.graph.nodes if n.meta.get("atalla_op") == "maxpool"]
    assert len(pools) == 1 and pools[0].meta["tile_config"].params["H_out"] == 2
