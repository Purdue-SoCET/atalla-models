"""End-to-end verdict and exit code of ``run_graph.py --mode validate``.

Before 2026-11-29 a numerically wrong chained run printed ``RELAXED PASS`` (or nothing)
and exited 0 unless ``--strict-end`` was passed. Now:

* default (and ``--strict-end``): strict thresholds enforced, exit 1 on a miss;
* ``--relaxed-end``: strict miss with output cos > 0.95 prints RELAXED PASS, exit 0;
  cos <= 0.95 still exits 1;
* ``strict_pass`` / ``strict_fail_reasons`` / ``verdict`` are in the metrics JSON either way.

Run (from repo root):
    ~/.venvs/atalla/bin/python -m pytest atalla-graph/tests/test_validate_verdict.py -q

The CLI cases run the ``basic`` model on the emulator (~5 s each) with the emulator
read-back corrupted in-process, so no kernel has to be broken to exercise a failure.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

GRAPH_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GRAPH_DIR))

from run_graph import end_to_end_verdict, RELAXED_MIN_COS  # noqa: E402


def _m(cos=1.0, rel_l2=0.0, relmax=0.0):
    return {"cos_sim": cos, "rel_l2_error": rel_l2, "rel_max_abs_error": relmax}


class VerdictUnit(unittest.TestCase):
    def test_strict_pass(self):
        e = _m(0.9999, 0.01, 0.02)
        for enforced in (True, False):
            self.assertEqual(end_to_end_verdict({"Output": e}, e, "chained", enforced),
                             ("pass", True, []))

    def test_strict_miss_enforced_vs_relaxed(self):
        # The AlexNetSmall scale-0.05 shape before the maxpool fix: cos high, rel_l2 > 0.02.
        e = _m(0.99985, 0.020024, 0.03913)
        v, sp, why = end_to_end_verdict({"Output": e}, e, "chained", True)
        self.assertEqual((v, sp), ("fail", False))
        self.assertEqual(why, ["Output: rel_l2 0.020024 > 0.02"])
        v, sp, why = end_to_end_verdict({"Output": e}, e, "chained", False)
        self.assertEqual((v, sp, len(why)), ("relaxed_pass", False, 1))

    def test_garbage_fails_in_every_mode(self):
        e = _m(0.156352, 5.2e16, 7.8e16)   # scale 0.125 before the fix
        for mode, enforced in (("chained", True), ("chained", False), ("oracle", False)):
            v, sp, _ = end_to_end_verdict({"Output": e}, e, mode, enforced)
            self.assertEqual(v, "fail", (mode, enforced))
        self.assertLess(e["cos_sim"], RELAXED_MIN_COS)

    def test_nan_metrics_fail(self):
        e = _m(math.nan, math.nan, math.nan)
        v, sp, why = end_to_end_verdict({"Output": e}, e, "chained", True)
        self.assertEqual((v, sp, len(why)), ("fail", False, 3))
        self.assertEqual(end_to_end_verdict({"Output": e}, e, "chained", False)[0], "fail")

    def test_oracle_is_never_strict(self):
        e = _m(0.99, 0.5, 0.5)
        self.assertEqual(end_to_end_verdict({"Output": e}, e, "oracle", False),
                         ("relaxed_pass", None, []))

    def test_training_loss_and_gradients_gate(self):
        out = _m(1.0, 0.0, 0.0)
        cmp_ = {"Output": out, "Loss": _m(0.0, 0.001, 0.001), "Gradient w": _m(0.9, 0.001, 0.001)}
        v, sp, why = end_to_end_verdict(cmp_, out, "chained", True)
        self.assertEqual((v, sp), ("fail", False))
        self.assertEqual(why, ["Gradient w: cos 0.900000 < 0.999"])   # scalar-loss cos is not gated

    def test_missing_output(self):
        self.assertEqual(end_to_end_verdict({}, None, "chained", True)[0], "fail")
        self.assertEqual(end_to_end_verdict({}, None, "chained", False)[0], None)
        self.assertEqual(end_to_end_verdict({}, None, "oracle", False), (None, None, []))


_RUNNER = r"""
import sys
import run_graph
factor = float(sys.argv.pop(1))
_orig = run_graph._read_bf16
if factor != 1.0:
    state = {"n": 0}
    def _corrupt(mem, addr, count):
        # Corrupt every emulator read-back: scale, and flip the sign of every other
        # element when factor < 0 so the direction (cosine) is destroyed too.
        out = _orig(mem, addr, count) * abs(factor)
        if factor < 0:
            out[::2] *= -1.0
        return out
    run_graph._read_bf16 = _corrupt
run_graph.main()
"""


def _cli(factor: float, *flags: str):
    with tempfile.TemporaryDirectory() as td:
        mj = Path(td) / "m.json"
        res = subprocess.run(
            [sys.executable, "-c", _RUNNER, str(factor), "--model", "basic", "--mode", "validate",
             "--seed", "42", "--out-dir", str(Path(td) / "out"), "--metrics-json", str(mj), *flags],
            cwd=str(GRAPH_DIR), capture_output=True, text=True,
        )
        metrics = json.loads(mj.read_text()) if mj.exists() else None
        return res.returncode, res.stdout, metrics


class VerdictCli(unittest.TestCase):
    def test_clean_run_default_is_strict_pass(self):
        rc, out, m = _cli(1.0)
        self.assertEqual(rc, 0, out[-1500:])
        self.assertIn("PASS (strict:", out)
        self.assertNotIn("RELAXED", out)
        self.assertEqual((m["verdict"], m["strict_pass"], m["strict_end_to_end"]), ("pass", True, True))

    def test_magnitude_error_fails_by_default_relaxed_is_opt_in(self):
        # Output scaled: direction kept (cos > 0.95), magnitude wrong (rel_l2 >> 0.02).
        rc, out, m = _cli(1.05)
        self.assertGreater(m["end_to_end"]["cos_sim"], RELAXED_MIN_COS)
        self.assertGreater(m["end_to_end"]["rel_l2_error"], 0.02)
        self.assertEqual(rc, 1, out[-1500:])
        self.assertIn("FAIL (strict chained end-to-end", out)
        self.assertEqual((m["verdict"], m["strict_pass"]), ("fail", False))
        self.assertTrue(m["strict_fail_reasons"])

        rc, out, m = _cli(1.05, "--strict-end")           # legacy flag: same as default
        self.assertEqual((rc, m["verdict"]), (1, "fail"))

        rc, out, m = _cli(1.05, "--relaxed-end")
        self.assertEqual(rc, 0, out[-1500:])
        self.assertIn("RELAXED PASS", out)
        self.assertIn("STRICT THRESHOLDS NOT MET", out)
        self.assertEqual((m["verdict"], m["strict_pass"], m["strict_end_to_end"]),
                         ("relaxed_pass", False, False))

    def test_wrong_direction_fails_even_relaxed(self):
        rc, out, m = _cli(-1.0, "--relaxed-end")
        self.assertLessEqual(m["end_to_end"]["cos_sim"], RELAXED_MIN_COS)
        self.assertEqual(rc, 1, out[-1500:])
        self.assertIn("FAIL (relaxed: output cos", out)
        self.assertEqual(m["verdict"], "fail")


if __name__ == "__main__":
    unittest.main()
