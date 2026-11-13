"""SGD weight update in training schedules.

The graph/reference tests and the FP32 arithmetic test need only PyTorch (and
gcc for the latter). The compile test needs the AtallaC compiler, and the
end-to-end tests need the compiler and functional simulator, like
tests/test_schedule.py.
"""
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codegen.kernel_schedule import build_schedule, schedule_issues
from graph.optimizer import bf16_learning_rate
from kernels.training import fp32_add_inline, fp32_mul_inline, fp32_sub_inline
from run_graph import build_graph, load_model, verify_schedule

PRECISIONS = ("bf16", "fp32-master")
LR = 1e-3


def _training_graph(precision, lr=LR):
    torch.manual_seed(42)
    model, x, target = load_model("basic")
    gm = build_graph(model, x, verbose=False, include_backward=True, example_target=target,
                     loss_fn=nn.MSELoss(), sgd_lr=lr, sgd_precision=precision)
    return model, x, target, gm


@pytest.mark.parametrize("precision", PRECISIONS)
def test_graph_applies_sgd_like_pytorch(precision):
    model, x, target, gm = _training_graph(precision)
    with torch.no_grad():
        prediction, loss, grads, updates = gm(x.bfloat16(), target)
    params = dict(model.named_parameters())
    assert set(updates["weights"]) == set(params)
    for name, new in updates["weights"].items():
        w, g = params[name].detach(), grads[name]
        if precision == "bf16":
            expected = w + g * -bf16_learning_rate(LR)
        else:
            master = w.float() - g.float() * torch.tensor(LR, dtype=torch.float32)
            assert torch.equal(updates["master"][name], master)
            expected = master.bfloat16()
        assert new.dtype == torch.bfloat16
        assert torch.equal(new, expected), name
    assert gm.meta["sgd"]["precision"] == precision
    assert not schedule_issues(gm)


def test_bf16_update_loses_most_small_steps():
    """The effect the FP32 master copy exists to fix, measured on the reference."""
    from graph.optimizer import sgd_summary

    results = {}
    for precision in PRECISIONS:
        _, x, target, gm = _training_graph(precision)
        values = {}

        class Recorder(torch.fx.Interpreter):
            def run_node(self, node):
                value = super().run_node(node)
                if isinstance(value, torch.Tensor):
                    values[node.name] = value.detach().float().numpy()
                return value

        with torch.no_grad():
            Recorder(gm).run(x.bfloat16(), target)
        results[precision] = sgd_summary(gm, values, source="pytorch")
    assert results["bf16"]["bf16_weights_unchanged_fraction"] > 0.5
    assert results["bf16"]["mean_applied_fraction"] < 0.5
    assert results["fp32-master"]["master_unchanged_fraction"] < 0.01
    assert results["fp32-master"]["mean_applied_fraction"] > 0.99


def test_sgd_argument_errors():
    torch.manual_seed(42)
    model, x, target = load_model("basic")
    with pytest.raises(ValueError, match="include_backward"):
        build_graph(model, x, verbose=False, sgd_lr=LR)
    for bad in (dict(sgd_lr=-1.0), dict(sgd_lr=float("nan")), dict(sgd_lr=LR, sgd_precision="fp16")):
        with pytest.raises(ValueError):
            build_graph(model, x, verbose=False, include_backward=True, example_target=target,
                        loss_fn=nn.MSELoss(), **bad)


@pytest.mark.parametrize("precision", PRECISIONS)
def test_schedule_returns_updated_weights(precision):
    _, x, target, gm = _training_graph(precision)
    schedule = build_schedule(gm, {"x": x.bfloat16(), "target": target})
    updates = schedule.manifest["outputs"][3]
    assert set(updates["weights"]) == set(gm.meta["sgd"]["parameters"])
    assert all(d["dtype"] == "bfloat16" for d in updates["weights"].values())
    operations = [k["operation"] for k in schedule.manifest["kernels"]]
    if precision == "fp32-master":
        assert all(d["dtype"] == "float32" for d in updates["master"].values())
        assert operations.count("sgd_update") == 6
    else:
        assert "master" not in updates
        assert "sgd_update" not in operations


def _fp32_cases(count, seed=1):
    rng = np.random.default_rng(seed)
    special = np.array([0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF, 0x00800000,
                        0x3F800000, 0xBF800000, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000,
                        0x7FC00000, 0x7F800001, 0x34000000, 0x0C000000], dtype=np.uint64).astype(np.uint32)

    def values():
        kinds = rng.integers(0, 6, count)
        bits = rng.integers(0, 2**32, count, dtype=np.uint64).astype(np.uint32)
        moderate = (rng.integers(100, 155, count).astype(np.uint32) << 23) | (bits & 0x807FFFFF)
        out = np.where(kinds == 0, bits, moderate)
        out = np.where(kinds == 1, bits & 0x807FFFFF, out)
        out = np.where(kinds == 2, (rng.integers(0, 4, count).astype(np.uint32) << 23) | (bits & 0x807FFFFF), out)
        out = np.where(kinds == 3, special[rng.integers(0, len(special), count)], out)
        return out.astype(np.uint32)

    a, b = values(), values()
    near = rng.random(count) < 0.15
    b = np.where(near, (a.astype(np.int64) + rng.integers(-3, 4, count)).astype(np.uint32), b)
    sgd = rng.random(count) < 0.2
    lrs = np.array([1e-1, 1e-2, 1e-3, 1e-4, 3e-4], dtype=np.float32).view(np.uint32)
    a = np.where(sgd, lrs[rng.integers(0, len(lrs), count)], a)
    b = np.where(sgd, b & 0xFFFF0000, b)
    return rng.integers(0, 3, count).astype(np.int32), a, b


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a host C compiler")
def test_inline_fp32_matches_numpy_bit_for_bit(tmp_path):
    functions = "".join(
        f"int test_{name}(int a, int b) {{\n    int out = 0;\n{gen('t_', 'a', 'b', '(long)&out')}\n"
        "    return out;\n}\n"
        for name, gen in (("add", fp32_add_inline), ("sub", fp32_sub_inline), ("mul", fp32_mul_inline)))
    (tmp_path / "fp32.c").write_text(functions + r'''
#include <stdio.h>
int main(int argc, char **argv) {
    FILE *in = fopen(argv[1], "rb");
    FILE *out = fopen(argv[2], "wb");
    int v[3];
    while (fread(v, sizeof(int), 3, in) == 3) {
        int r = v[0] == 0 ? test_add(v[1], v[2]) : v[0] == 1 ? test_sub(v[1], v[2]) : test_mul(v[1], v[2]);
        fwrite(&r, sizeof(int), 1, out);
    }
    fclose(in);
    fclose(out);
    return 0;
}
''')
    subprocess.run(["gcc", "-O2", "-fwrapv", "-o", str(tmp_path / "fp32"), str(tmp_path / "fp32.c")],
                   check=True)
    ops, a, b = _fp32_cases(300_000)
    np.stack([ops, a.view(np.int32), b.view(np.int32)], axis=1).tofile(tmp_path / "in.bin")
    subprocess.run([str(tmp_path / "fp32"), str(tmp_path / "in.bin"), str(tmp_path / "out.bin")], check=True)
    got = np.fromfile(tmp_path / "out.bin", dtype=np.uint32)
    fa, fb = a.view(np.float32), b.view(np.float32)
    with np.errstate(all="ignore"):
        want = np.where(ops == 0, fa + fb, np.where(ops == 1, fa - fb, fa * fb)).astype(np.float32)
    same = (got == want.view(np.uint32)) | (np.isnan(want) & np.isnan(got.view(np.float32)))
    assert same.all(), f"{int((~same).sum())} mismatches, first at index {int(np.flatnonzero(~same)[0])}"


@pytest.mark.parametrize("precision", PRECISIONS)
def test_schedule_compiles(tmp_path, precision):
    from codegen.c_emitter import _COMPILER
    if not (_COMPILER / "atalla_cc").exists():
        pytest.skip("AtallaC compiler not found")
    _, x, target, gm = _training_graph(precision)
    schedule = build_schedule(gm, {"x": x.bfloat16(), "target": target})
    schedule.write(str(tmp_path))
    subprocess.run([sys.executable, "atalla_cc", "-p", "-S", str(tmp_path / "graph_schedule.c"),
                    "-o", str(tmp_path / "graph_schedule.s")], cwd=_COMPILER, check=True)


@pytest.mark.parametrize("precision", PRECISIONS)
def test_sgd_schedule_on_simulator(tmp_path, precision):
    _, x, target, gm = _training_graph(precision)
    schedule = build_schedule(gm, {"x": x.bfloat16(), "target": target})
    schedule.write(str(tmp_path))
    report = verify_schedule(schedule, gm, x, str(tmp_path), verbose=False, expected_output=target)
    assert report["passed"], report
    device, reference = report["sgd"]["device"], report["sgd"]["reference"]
    assert device["moving_elements"] > 0
    updates = report["outputs"][3]
    if precision == "fp32-master":
        # The emulated FP32 update is exact: given the gradients the device
        # computed, every master must match NumPy float32 bit for bit.
        arrays = np.load(tmp_path / "schedule_outputs.npz")
        lr = np.float32(LR)
        for name, descriptor in updates["master"].items():
            grad = arrays[f"result_{report['outputs'][2][name]['node']}"].astype(np.float32)
            old = getattr(gm, gm.meta["sgd"]["master_buffers"][name]).numpy()
            expected = (old - grad.reshape(old.shape) * lr).astype(np.float32)
            got = arrays[f"result_{descriptor['node']}"].astype(np.float32).reshape(old.shape)
            assert np.array_equal(got.view(np.uint32), expected.view(np.uint32)), name
        assert device["master_unchanged_fraction"] < 0.01
    else:
        assert math.isclose(device["bf16_weights_unchanged_fraction"],
                            reference["bf16_weights_unchanged_fraction"], abs_tol=0.05)
