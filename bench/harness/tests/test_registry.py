from __future__ import annotations

from pathlib import Path

import pytest

from bench import harness  # noqa: F401  (registers the real adapters)
from bench.harness import adapters, models
from bench.harness.adapters import Registry, RunSpec, Support

from harness_fakes import FakePath, FakeTarget

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_register_lookup_duplicate_unknown():
    reg = Registry()
    reg.register_path(FakePath())
    reg.register_target(FakeTarget("fsim"))
    assert reg.get_path("elf").name == "elf" and reg.get_target("fsim").name == "fsim"
    with pytest.raises(ValueError):
        reg.register_path(FakePath())
    with pytest.raises(ValueError):
        reg.register_target(FakeTarget("fsim"))
    with pytest.raises(KeyError):
        reg.get_path("nope")
    with pytest.raises(KeyError):
        reg.get_target("nope")


def test_combined_support_is_the_weaker_side_with_both_reasons(cfg):
    reg = Registry()
    reg.register_path(FakePath())
    reg.register_target(FakeTarget("fsim"))
    reg.register_target(FakeTarget("cycle", level="experimental", available=False, reason="no simulator here"))
    reg.register_target(FakeTarget("rtl", level="unsupported", available=False, reason="never loaded"))
    ok = reg.combined_support("elf", "fsim", RunSpec("m", "elf", ("fsim",)), cfg)
    assert ok.level == "supported" and ok.usable and ok.reason is None
    exp = reg.combined_support("elf", "cycle", RunSpec("m", "elf", ("cycle",)), cfg)
    assert exp.level == "experimental" and not exp.usable and exp.reason == "no simulator here"
    both = reg.combined_support("elf", "rtl", RunSpec("nope", "elf", ("rtl",)), cfg)
    assert both.level == "unsupported" and "no such model" in both.reason and "never loaded" in both.reason


def test_support_needs_a_reason_when_not_usable():
    with pytest.raises(ValueError):
        Support("unsupported", False, None)
    with pytest.raises(ValueError):
        Support("supported", False, "")
    with pytest.raises(ValueError):
        Support("fine", True, None)


def test_real_registry_has_the_documented_names():
    assert set(adapters.REGISTRY.paths) <= {"fx", "elf", "mlir"} and "fx" in adapters.REGISTRY.paths
    assert set(adapters.REGISTRY.targets) <= {"fsim", "cycle", "rtl"} and "fsim" in adapters.REGISTRY.targets


def test_fx_model_set_equals_run_graph_choices():
    assert list(models.FX_MODELS) == models.scan_run_graph_models(REPO_ROOT)
    assert set(models.SIZE_PARAMS) == set(models.FX_MODELS)


def test_elf_model_names_are_parsed_not_imported(tmp_path):
    f = tmp_path / "run_schedule.py"
    f.write_text('import torch_that_does_not_exist\nMODEL_NAMES = ("basic", "alexnet_small")\n')
    assert models.parse_model_names(f) == ("basic", "alexnet_small")
    assert models.parse_model_names(tmp_path / "missing.py") is None
    f.write_text("MODEL_NAMES = compute()\n")
    assert models.parse_model_names(f) is None
