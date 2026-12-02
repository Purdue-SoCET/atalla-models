"""Maxpool through the full graph pipeline (plan -> emit -> emulator -> maxpool_post).

``tests/kernels/test_maxpool.py`` checks the kernel in isolation; this checks that the
planner/emitter route W > 32 and H > 32 pools to the emulator (they used to fall back to
NumPy for W > 32 and overflow the SDMA row field for H > 32), that the hardware-inherent
limit (pool > 32) is an explicit NumPy fallback, and that unsupported MaxPool2d options
raise instead of being ignored.

Run (from repo root):
    ~/.venvs/atalla/bin/python -m pytest atalla-graph/tests/test_maxpool_graph.py -q
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

GRAPH_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GRAPH_DIR))

from run_graph import build_graph, run_validate  # noqa: E402


class _Pool(nn.Module):
    """run_graph expects the input placeholder to be named ``x``."""

    def __init__(self, *args, **kw):
        super().__init__()
        self.pool = nn.MaxPool2d(*args, **kw)

    def forward(self, x):
        return self.pool(x)


def _validate(model: nn.Module, x: torch.Tensor):
    gm = build_graph(model.eval(), x, verbose=False)
    with tempfile.TemporaryDirectory() as td:
        return run_validate(gm, model, x, td, verbose=False, strict_end_to_end=True)


class MaxpoolGraph(unittest.TestCase):
    def test_wide_and_tall_pools_run_on_emulator(self):
        torch.manual_seed(42)
        for shape, pool, stride in (((1, 3, 40, 48), 2, 2), ((1, 2, 70, 36), 3, 2)):
            with self.subTest(shape=shape, pool=pool, stride=stride):
                res = _validate(_Pool(pool, stride), torch.randn(*shape))
                self.assertEqual((res["stats"]["emulated"], res["stats"]["numpy"]), (1, 0))
                self.assertEqual(res["verdict"], "pass", res["strict_fail_reasons"])
                # max of BF16 values is exact
                self.assertEqual(res["end_to_end"]["max_abs_error"], 0.0)

    def test_pool_larger_than_scratchpad_is_explicit_numpy_fallback(self):
        torch.manual_seed(42)
        res = _validate(_Pool(33, 33), torch.randn(1, 1, 66, 66))
        self.assertEqual((res["stats"]["emulated"], res["stats"]["numpy"]), (0, 1))
        self.assertEqual(res["end_to_end"]["max_abs_error"], 0.0)

    def test_unsupported_options_raise(self):
        for kw in (dict(padding=1), dict(dilation=2), dict(ceil_mode=True)):
            with self.subTest(**kw):
                with self.assertRaises(NotImplementedError):
                    build_graph(_Pool(3, 2, **kw).eval(),
                                torch.randn(1, 1, 16, 16), verbose=False)


if __name__ == "__main__":
    unittest.main()
