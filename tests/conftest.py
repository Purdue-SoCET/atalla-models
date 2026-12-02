"""Shared fixtures for the repository-level tests.

Two kernel sources live in this tree (``ATALLA_KERNEL_SOURCE``, see
``kernels/common.py``).  Tests written for the standalone runtime-configured C
kernels opt in with::

    pytestmark = pytest.mark.usefixtures("runtime_kernels")

Every other test runs with the default generated kernels, whatever the caller's
environment says.
"""
import pytest


@pytest.fixture(autouse=True)
def _default_kernel_source(monkeypatch):
    monkeypatch.delenv("ATALLA_KERNEL_SOURCE", raising=False)


@pytest.fixture
def runtime_kernels(_default_kernel_source, monkeypatch):
    monkeypatch.setenv("ATALLA_KERNEL_SOURCE", "runtime")
