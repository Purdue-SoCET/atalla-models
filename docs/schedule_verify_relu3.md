# Single-program schedule verify: the AlexNetSmall `relu_3` result, and the verify gate

Measured 2026-11-29 on branch `close/pr6` (base: PR #6 head `780b6da`), compiler `351b5fab`,
functional_sim `f159f0d`, Python 3.11 venv, functional simulator only (no cycle or RTL numbers).

## What was reported

```bash
cd atalla-graph
python run_graph.py --model alexnet_small --scale 0.01 --mode schedule --verify-schedule --seed 42
```

On `780b6da` this ended `Overall: FAIL` and a `RuntimeError` traceback (exit 1) because one
intermediate, `relu_3`, measured `rel_l2 = 0.0200424` against the limit `0.02`. The graph output
`add_2` passed (`rel_l2 = 0.00128689`). Per-node `--mode validate` on the same seed exits 0.

## Finding: not a schedule bug

`scripts/diff_schedule_vs_pernode.py` runs the per-node chained validate and the single program for
the same model and seed and compares every scheduled node.

```bash
python scripts/diff_schedule_vs_pernode.py --model alexnet_small --scale 0.01 --seed 42
```

1. **The single program is bit-identical to per-node chained validate at all 21 nodes**
   (`max |schedule - per-node| = 0` for every node, seeds 0-9 and 42: 11 seeds x 21 nodes). A stale
   scratchpad, overlapping DRAM buffer, wrong tile or missing wait in the single program would
   show up as a mismatch here; there is none.
2. **Per-node validate reports the same number.** Its log line for `relu_3` at seed 42 is
   `rel_l2=0.020042`. Validate exits 0 only because it has never gated on intermediates: its
   strict gate (`--strict-end`) checks prediction, loss and gradients. The two modes differed in
   what they gate on, not in what they compute.
3. **The ReLU kernel is exact.** `relu_3 == max(0, simulator conv2d_3 output)` element for element
   (true for all seven ReLUs). With `--validate-inputs oracle` (reference input) `relu_3` has
   `rel_l2 = 0`.
4. **The number is a conditioning effect of the relative metric.** At seed 42, scale 0.01:

   | | `conv2d_3` (input of `relu_3`) | `relu_3` |
   |---|---|---|
   | elements / non-zero in reference | 128 / 128 | 128 / **12** |
   | reference L2 norm | 2.5149 | **0.1180** |
   | error L2 norm (sim - ref) | 0.008717 | 0.002366 |
   | rel_l2 | 0.0034662 | **0.0200424** |
   | max abs error | 0.001953 | 0.001343 |
   | BF16 PyTorch reference vs FP32 arithmetic, rel_l2 | 0.00199 | **0.01109** |

   ReLU removes 116 of 128 elements and 95% of the norm (2.515 -> 0.118) but only 73% of the
   absolute error (0.00872 -> 0.00237), because the surviving values are small (mean 0.0267) while
   their absolute error was set by the conv's dynamic range: the largest error, 0.00134, is 0.69 of
   one BF16 ulp (0.00195) at the conv output's maximum magnitude. The denominator shrinks 21x, the
   numerator 3.7x, so rel_l2 grows 5.8x. The BF16 PyTorch reference itself is 0.011 away from FP32
   arithmetic at this node (5.6x its distance at `conv2d_3`), i.e. the reference is not accurate to
   the 0.02 limit here either. The next layer restores a dense tensor and the error returns to
   `rel_l2 = 0.00154` at `conv2d_4`.

Chained error along the forward path at seed 42 (rel_l2 vs BF16 PyTorch; identical in both modes):

```
conv2d 0.00270  relu 0.00294  pool 0.00291  conv2d_1 0.00368  relu_1 0.00359  pool_1 0.00342
conv2d_2 0.00514  relu_2 0.00517  conv2d_3 0.00347  relu_3 0.02004  conv2d_4 0.00154
relu_4 0.00154  pool_2 0.00151  matmul 0.00274  add 0.00210  relu_5 0.00295  matmul_1 0.00367
add_1 0.00240  relu_6 0.00220  matmul_2 0.00356  add_2 0.00129
```

There is no monotonic accumulation: the error stays in 0.0013-0.0052 everywhere except the one
sparse ReLU output. With oracle inputs the local `conv2d_3` kernel error alone is `rel_l2 = 0.00228`
(chained: 0.00347).

Seed sweep (alexnet_small, scale 0.01, single program; "worst" is the node with the largest rel_l2):

| seed | worst node | worst rel_l2 | non-zero / elems at worst node | `relu_3` rel_l2 | final `add_2` rel_l2 | all 21 nodes bit-identical to per-node |
|---|---|---|---|---|---|---|
| 0 | relu_4 | 0.00870925 | 52 / 128 | 0.00274355 | 0.00419857 | yes |
| 1 | conv2d_2 | 0.00860759 | 192 / 192 | 0.00237448 | 0.00218825 | yes |
| 2 | relu_1 | 0.00924811 | 6 / 256 | 0.00136338 | 0.00181359 | yes |
| 3 | matmul_1 | 0.00285353 | 40 / 40 | 0 (all-zero output) | 0 | yes |
| 4 | conv2d_3 | 0.00776255 | 128 / 128 | 0.00739289 | 0.00168082 | yes |
| 5 | pool_1 | 0.013194 | 8 / 64 | 0.00272782 | 0.00399627 | yes |
| 6 | relu_1 | 0.0140898 | 8 / 256 | 0.00245441 | 0.0040745 | yes |
| 7 | relu_2 | 0.0143965 | 42 / 192 | 0.00398332 | 0.00222431 | yes |
| 8 | conv2d_1 | 0.00463969 | 256 / 256 | 0.00276919 | 0.000945217 | yes |
| 9 | conv2d_3 | 0.00698661 | 128 / 128 | 0.00657146 | 0.00181705 | yes |
| 42 | relu_3 | 0.0200424 | 12 / 128 | 0.0200424 | 0.00128689 | yes |

The largest values are at sparse ReLU / pool outputs (6/256, 8/256, 8/64, 12/128 non-zero).
Seed 42 is the only one of the 11 over 0.02, by 0.2%. Seed 3 is a dead network at this scale (every
activation after `relu_3` is zero), so its perfect score carries no information.

## What changed in the gate (thresholds unchanged)

The limits are still `cos >= 0.999`, `rel_l2 <= 0.02`, `relmax <= 0.05`. Nothing was loosened.

* `--verify-schedule` now exits on the **graph outputs** (prediction; plus loss and every
  gradient for `--training`), which is what `--mode validate --strict-end` gates on.
* Every kernel output is still compared and printed with its exact numbers. A node over a limit is
  printed as `OVER`, listed again as `WARNING intermediate <node>: <metric>=<value> > <limit>`, and
  recorded in `schedule_verify.json` (`intermediate_failures`, `over_threshold`).
* `schedule_verify.json["passed"]` keeps its old meaning: **all** comparisons within limits. New
  keys: `outputs_passed`, `gate`, `gate_passed`, `output_failures`, `intermediate_failures`,
  `coverage`. The pytest suite still asserts `report["passed"]` (all-node strict) for every
  schedule it verifies.
* `--strict-intermediates` restores the previous behaviour (any node over a limit fails, exit 1).
* A comparison that cannot be made (shape or read error) fails the run regardless of the gate.
* Failures exit with a one-line `ERROR:` and code 1 instead of a traceback.

Seed 42 now prints:

```
  relu_3 (relu): OVER cos=0.999837, max_abs=0.00134277, rmse=0.000209096, rel_l2=0.0200424, relmax=0.0219124
  ...
  Graph outputs (1): PASS (cos>=0.999, rel_l2<=0.02, relmax<=0.05)
  All nodes strict (21 comparisons): FAIL (cos>=0.999, rel_l2<=0.02, relmax<=0.05)
    WARNING intermediate relu_3: rel_l2=0.0200424 > 0.02
    Intermediates over the threshold do not fail the run by default; --strict-intermediates makes them fatal.
  Overall: PASS (gate: graph outputs; cos>=0.999, rel_l2<=0.02, relmax<=0.05)
```

Why gating on outputs is defensible here, and its limit: an intermediate relative error is only
meaningful when the tensor is dense; after a ReLU that zeroes most elements the same absolute error
is divided by a much smaller norm. The output gate cannot hide an error that reaches the prediction,
loss or a gradient. It can hide an error confined to a value that does not influence any output;
use `--strict-intermediates` (or read the `WARNING` lines) when that matters, for example when
handing a per-layer golden to RTL.

## Coverage reporting (validate and schedule)

Every run now prints a `COVERAGE` line, also with `--quiet`, and records it (`coverage` in
`--metrics-json`, in the `done` progress event, and in `schedule_verify.json`).

Validate distinguishes:

* **emulated**: compiled and run on the functional simulator.
* **host NumPy**: computed on the host (emitter fallback or override).
* **skipped**: override identity.
* **passthrough, layout-only**: host reshape / transpose / eval-dropout / alias / dtype cast /
  `ones_like` of the *chained* value. No arithmetic, no reference data.
* **passthrough, reference**: the PyTorch reference activation is copied in (or the op is not
  executed at all). This also resets the accumulated error for everything downstream.

`--strict-coverage` (alias `--no-passthrough`) exits 3 when any operator is host NumPy, skipped or
reference passthrough, and names them. Layout-only passthrough is listed but allowed.

Validate coverage at seed 42 (`--mode validate --quiet --strict-coverage`, default kernels):

| model | operators | emulated | host NumPy | layout-only passthrough | reference passthrough | `--strict-coverage` |
|---|---|---|---|---|---|---|
| basic | 11 | 10 | 0 | 1 (transpose) | 0 | PASS |
| alexnet_small @0.01 | 25 | 21 | 0 | 4 (flatten 1, transpose 3) | 0 | PASS |
| layernorm_smoke | 4 | 3 | 0 | 1 (transpose) | 0 | PASS |
| vit_micro | 28 | 19 | 2 (atalla_sdpa, gelu) | 7 (transpose) | 0 | FAIL, exit 3 |
| gpt2_mlp | 9 | 6 | 1 (gelu) | 2 (transpose) | 0 | FAIL, exit 3 |
| gpt2_attn | 20 | 15 | 0 | 5 (transpose) | 0 | PASS |
| gpt2_block | 29 | 21 | 1 (gelu) | 7 (transpose) | 0 | FAIL, exit 3 |
| basic `--training` | 42 | 24 | 0 | 18 (transpose 8, flatten 3, alias 4, _to_copy 2, ones_like 1) | 0 | PASS |
| layernorm_smoke `--training` | 22 | 6 | 0 | 8 (transpose 4, flatten 1, _to_copy 2, ones_like 1) | 8 (native_layer_norm 1, native_layer_norm_backward 1, getitem 6) | FAIL, exit 3 |

Single-program schedules have no host path: every operator is an AtallaC kernel call or an
in-program copy/alias, `build_schedule` raises for an operator without an adapter, and the
`COVERAGE (schedule)` line reports `host NumPy 0, passthrough 0`. In schedule mode `vit_micro`'s
attention and GELU and `gpt2_block`'s GELU run on the simulator.

### A validate-mode error this exposed (fixed)

In `--training` validate, `aten.alias`, `aten._to_copy` and `aten.ones_like` nodes had no emitter
and were filled from the PyTorch reference. In `basic --training` that reset the chained error
between the loss kernels and the gradient kernels, so validate printed every gradient as exact
(`cos=1.000000, max_abs=0`) although `mse_loss_backward` upstream was at `rel_l2 = 0.0033`.
These three ops are now derived from the chained value. Measured after the change (seed 0,
`--mode validate --training --strict-end --all-gradient-losses`): loss `rel_l2 = 0.00616` (unchanged),
gradients `rel_l2` 0.0035-0.0057, `cos >= 0.999989`, strict PASS. The earlier
"worst gradient cos = 1.000000" figure in `docs/ENVIRONMENT.md` was an artefact of the injection.

## `--training` in the default mode (`--mode both`)

`run_graph.py --model basic --training` raised `NotImplementedError` at `run_graph.py:499` on
`main` (a4bfa93), where backward schedules did not exist. On this branch the default mode runs
per-node validate and then emits the single-program schedule; measured exit codes with
`--training --quiet` and no `--mode` (seed 0): basic 0, layernorm_smoke 0, gpt2_block 0,
vit_micro 0, alexnet_small 0. `alexnet_small --training` validate crashed before this branch's
`c_emitter` fix (`RuntimeError: .numpy() is not supported for tensor subclasses`: the conv weight
was read from make_fx's FakeTensor metadata instead of the module attribute); that is also what
failed `test_training_models_have_complete_adapters[alexnet_small]`.

If a graph contains an operator without a schedule adapter, the CLI now exits 2 with
`ERROR: single-program schedule is not available for --model ...: <node>: <reason>` and points at
`--check-schedule`, instead of a traceback.

Training coverage, default mode, seed 0 (validate vs the single program for the same graph):

| model `--training` | operators | validate: emulated | host NumPy | layout-only | reference passthrough (not executed on Atalla in validate) | schedule: kernels + in-program layout |
|---|---|---|---|---|---|---|
| basic | 42 | 24 | 0 | 18 | 0 | 24 + 18 |
| layernorm_smoke | 22 | 6 | 0 | 8 | 8: native_layer_norm 1, native_layer_norm_backward 1, getitem 6 | 8 + 14 |
| gpt2_block | 114 | 47 | 1 (gelu) | 48 | 18: native_layer_norm 2, native_layer_norm_backward 2, gelu_backward 1, _softmax_backward_data 1, getitem 12 | 54 + 60 |
| vit_micro | 166 | 52 | 1 (gelu) | 91 | 22: native_layer_norm 2, native_layer_norm_backward 2, gelu_backward 1, _softmax_backward_data 1, expand 4, getitem 12 | 59 + 107 |
| alexnet_small @0.01 | 105 | 36 | 0 | 37 | 32: convolution_backward 5, max_pool2d_with_indices 3, max_pool2d_with_indices_backward 3, getitem 21 | 47 + 58 |

So for every training graph except `basic`, per-node validate does not execute the backward
kernels for LayerNorm, GELU, softmax, convolution or max-pool; those only run in the single
program. A training accuracy claim for these models has to come from `--mode schedule
--verify-schedule`, not from validate. Only `basic --training` was verified in schedule mode in
this pass (seeds 0 and 42, all 28 comparisons within limits).
