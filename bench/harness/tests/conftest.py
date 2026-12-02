"""Shared fixtures for the harness unit tests (no external tool is used)."""
from __future__ import annotations

import pytest

from harness_fakes import FakePath, FakeTarget, fake_runner  # noqa: F401  (also puts the repo on sys.path)

from bench.harness import config as hconfig
from bench.harness.adapters import Registry


@pytest.fixture
def cfg(tmp_path):
    """A Config with nothing configured and a command runner that never leaves the process."""
    c = hconfig.load(config_file="/dev/null", env={}, repo_root=tmp_path / "repo")
    c.runner = fake_runner()
    return c


@pytest.fixture
def make_registry():
    def make(path=None, **targets):
        reg = Registry()
        reg.register_path(path or FakePath())
        for name in ("fsim", "cycle", "rtl"):
            reg.register_target(targets.get(name) or FakeTarget(name))
        return reg
    return make
