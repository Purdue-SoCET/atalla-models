"""Unified benchmark harness: any model through a graph-compilation path onto simulators.

Importing this package registers the path and target adapters. Entry command:
``bench/atalla_bench.py``. Documentation: docs/HARNESS.md.
"""
from . import adapters  # noqa: F401
from . import paths_elf, paths_fx, paths_mlir, targets_cycle, targets_fsim, targets_rtl  # noqa: F401  (self-registering)
