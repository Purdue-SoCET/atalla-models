# atalla-graph: forward and backward graph capture

Pipeline overview and directory map: `../docs/REPO_GUIDE.md`. Setup: `../docs/ENVIRONMENT.md`.
Canonical runs (from this directory, with the 3.11 venv):

```bash
python run_graph.py --model basic --mode validate --out-dir out/graph --metrics-json out/graph/m.json
python run_graph.py --model basic --mode schedule --out-dir out/graph
python run_graph.py --model basic --mode validate --training --out-dir out/train
```

`build_graph` still returns a single `torch.fx.GraphModule`. Forward-only calls
use the existing trace, module lowering, shape propagation, normalization, and
tile planning pipeline:

```python
gm = build_graph(model, example_input)
prediction = gm(example_input.bfloat16())
```

To include the loss and parameter-gradient operations in that graph:

```python
import torch
import torch.nn.functional as F
from run_graph import build_graph, load_model

model, x, _expected = load_model("basic")   # (model, example_input, expected_output_or_None)
labels = torch.zeros(x.shape[0], dtype=torch.long)
gm = build_graph(
    model, x,
    include_backward=True,
    example_target=labels,
    loss_fn=F.cross_entropy,
)

prediction, loss, gradients = gm(x.bfloat16(), labels)
print(gradients["output.weight"])
gm.graph.print_tabular()
print("Operators needing planners/kernels:", gm.meta["pending_kernel_ops"])
```

The backward path starts with the same FX tracing and module lowering. It then
runs that lowered forward graph, a scalar loss function, and `torch.autograd.grad`
under `make_fx` to capture the actual tensor operations for all three stages.
Shape propagation, normalization, and tile planning run on the combined graph.
ATen names such as `aten.mm.default` identify PyTorch tensor operators; they are
retained as graph nodes, including operators whose Atalla kernels do not exist
yet. This tracing also expands the current fused `AtallaSdpa` leaf into its
constituent tensor operations.

Weights and buffers remain graph attributes (`get_attr` nodes), rather than extra
function inputs. Weights are shared with the model, so changing a weight changes
subsequent graph execution. The gradient dictionary uses the original model's
parameter names. Frozen parameters are omitted; unused trainable parameters have
gradient `None`. The graph returns gradients explicitly and does not accumulate
into `.grad` or perform an optimizer update.

As before, `build_graph` converts the model to BF16 and calls `.eval()`. This
captures evaluation-mode derivatives, including evaluation behavior for dropout
and batch normalization. Model computations and parameter gradients use BF16;
the loss function receives FP32 predictions and floating targets so CPU loss
backward operations such as MSE work. Integer class labels keep their dtype.
`loss_fn(prediction, target)` must return a scalar tensor. Input shapes, dtypes,
and model mode should match the capture when reusing the graph.

The reference for gradient correctness is the **lowered forward graph**. In
particular, the existing split of BF16 linear into matmul and bias add introduces
an extra rounding step compared with the original fused PyTorch linear operator.

Each node retains `atalla_op`, shape, tile, and DRAM metadata. Combined graphs
also provide:

- `phase`: `forward`, `loss`, or `backward` for computation nodes, classified by
  output dependencies; saved-value preparation belongs to its consuming stage.
- `parameter_name` / `buffer_name` on attributes that came from the model.
- `requires_kernel=True` and a tile config with `pending=True` for operators
  without a tile planner. `gm.meta["pending_kernel_ops"]` lists these operators;
  it is a planner work list, not a complete emitter-support inventory.
- `dram_outputs`: shape, dtype, address, and size for every tensor result,
  including tuple results such as convolution backward and pooling indices.

DRAM planning conservatively keeps separate allocations for intermediate results,
including forward values used in backward. Sizes account for BF16, FP32, and
integer tensors. Schedule execution supports BF16 tensors and FP32 storage with
explicit conversions, including basic-model forward/loss/backward execution.
Graphs requiring unavailable derivative kernels or integer computation are
rejected with a complete capability report. Validation can still use references
for unsupported computations; schedule execution never injects those references.
Validate mode also supports combined graphs: `run_graph.py --training` runs
forward, loss and backward nodes on the emulator and compares prediction, loss
and every parameter gradient (`run_validate(training=True, expected_output=...)`).

Graph capture tests (no accelerator kernels required):

```text
python -m pytest tests -q            # from atalla-graph/
python -m unittest discover -s tests -v
```

Models not registered in `load_model` on the current branch are skipped.

# Schedules using available forward and backward kernels

From the repository root:

```bash
python3 atalla-graph/run_graph.py --model basic --mode schedule --out-dir out/schedule
python3 atalla-graph/run_graph.py --model basic --mode schedule --out-dir out/schedule --verify-schedule
python3 atalla-graph/run_graph.py --model alexnet_small --mode schedule --out-dir out/alexnet_small --verify-schedule
python3 atalla-graph/run_graph.py --model vit_micro --mode schedule --out-dir out/schedule-vit --verify-schedule
python3 atalla-graph/run_graph.py --model basic --training --mode schedule --out-dir out/schedule-training --verify-schedule
python3 atalla-graph/run_graph.py --model vit_micro --training --mode schedule --check-schedule
```

The schedule prints each kernel's graph node, operation, function, source file,
output shape, and output address. `scripts/generate_schedule.py` delegates to
`codegen/kernel_schedule.py`, which reuses the source and configuration emitted
by `codegen/c_emitter.py`. It namespaces the kernels, replaces their individual
entry points with callable functions, and emits one `main()` with DMA copies
connecting live graph results. GEMM inputs are packed in the layout expected by
validation, and transposes are materialized rather than ignored.
Captured training operators also use `kernels/training.py`, which emits device
code directly against live buffers. Tuple results have separate buffers for
each tensor; `getitem` aliases the selected buffer, including absent masked
gradients. Pool indices are stored as exact int64 values and verified exactly.

`codegen/schedule_ops.py` is the adapter registry. It describes kernel sources,
configuration pointer fields, and supported configurations. The schedule builder
packs live graph values for each interface. Unsupported operations are collected
by `schedule_issues()` before emission; `--check-schedule` prints that report
without compiling or running the graph. Model-specific adapter changes are not
needed when the graph only uses supported operations/configurations.

| Operation | Device implementation / limits |
|---|---|
| Matmul / linear | Validation GEMM; leading input axes are flattened when the RHS is shared. Large M/N tails are padded and unpacked. Linear is lowered to matmul plus bias add. |
| Add / multiply / ReLU | Validation kernels, including multiple tiles and padded tails. |
| Softmax | Validation kernel; any axis, axis length <=32, with layout conversion. |
| LayerNorm | Validation kernel; normalized size must be a positive multiple of 32. |
| GELU | Existing `gelu_tanh.c` polynomial approximation; accuracy remains verified against PyTorch. |
| BatchNorm | Existing `batchnorm.c`; evaluation mode, batch-one NCHW, constant running statistics/affine parameters folded at compilation. |
| Average pool | Existing `avgpool.c`; batch-one NCHW, even H<=32, W=8, kernel=stride=2, no padding/ceil/divisor override. |
| Adaptive average pool | Global batch-one NCHW ->1x1, lowered to existing GEMM with constant averaging weights. |
| Upsample | Existing `upsample.c`; batch-one NCHW, even input W, nearest-neighbor 2x. |
| Attention | QK transpose -> GEMM -> scale -> softmax -> GEMM with V. B=1, sequence length <=32. Uses existing GEMM/mul/softmax kernels. |
| ReLU backward | Existing `threshold_backward.c`, threshold=0. |
| Native LayerNorm / backward | Device scalar reductions over arbitrary trailing normalized shapes; emits output, mean, reciprocal standard deviation, and masked input/weight/bias gradients. Optional affine parameters are supported. |
| Convolution backward | Non-transposed 2D NCHW; supports batch, groups, stride, padding, dilation, and masked input/weight/bias gradients. Forward convolution retains the limits below. |
| Native max-pool / backward | 2D NCHW, exact int64 argmax indices, first-index ties, padding, dilation, ceil mode, and accumulation for overlapping windows. |
| GELU backward | `none` and `tanh` derivatives; device EXP plus scalar arithmetic. The erf form uses a polynomial approximation. |
| Softmax backward | BF16 input dtype; any reduction axis. |
| Sum | Device scalar reduction over arbitrary axes, including more than 32 rows and partial column tiles; BF16 or FP32 results. |
| MSE forward/backward | Existing kernels, mean reduction. FP32 operands are staged as BF16; backward multiplies by the live incoming loss-gradient seed. |
| Layout / initialization | Reshape, transpose, permute, expand, contiguous, detach, evaluation dropout, ones initialization, and BF16/FP32 conversion. |

Backward schedules return prediction, loss, and the named gradient dictionary.
They do not accumulate into `.grad` or perform an optimizer step. The basic MLP
with MSE and the LayerNorm smoke model are verified end to end. AlexNetSmall,
LayerNorm smoke, and ViT Micro training graphs pass the adapter capability check.
The new training kernels prioritize correctness and general shapes; their scalar
loops can be slower than the existing vector kernels. A passing capability check
does not establish numerical accuracy: use `--verify-schedule` to compare every
intermediate, loss, and gradient against PyTorch with the existing thresholds.
Schedules never substitute reference values for device computations.

Full default AlexNetSmall and ViT Micro training schedules also compile and run,
but do not yet pass every strict numerical comparison. In the seed-42 run,
AlexNet's accumulated BF16 differences change one pool winner and some ReLU
decisions, which propagate into gradients. The pool indices match the live
simulator input exactly. ViT passes 83 of 85 comparisons; the remaining reduction
and its reshape differ by at most about 9e-6 on a near-zero bias gradient. These
failures remain visible; verification thresholds have not been relaxed.

Convolution currently requires batch-one NCHW, groups=1, dilation=1, and equal
strides/padding on both spatial axes. GEMM M/N dimensions above 32 must be multiples
of 32 with the current convolution kernel. The adapter builds im2col from live inputs,
packs OIHW weights for validation's GEMM kernel, initializes the bias, and converts
the GEMM output to NCHW. Maxpool requires batch-one NCHW, H/W<=32, a square window,
equal strides, no padding, dilation=1, and ceil_mode=False. It reuses validation's
vertical max kernel and performs horizontal max on the simulator too, rather than
using validation's host-side postprocessing. These adapters cover AlexNetSmall at
the default input size and scale.

Every run prints a `COVERAGE` line. In schedule mode all operators are AtallaC kernels
or in-program copies/aliases (host NumPy 0, passthrough 0). In validate mode the line
splits operators into emulated, host NumPy, skipped, layout-only passthrough (host
reshape of the chained value) and reference passthrough (PyTorch value copied in);
`--strict-coverage` / `--no-passthrough` exits 3 when anything is host NumPy, skipped
or reference passthrough. `scripts/diff_schedule_vs_pernode.py` checks that a single
program is bit-identical to per-node chained validate at every node.

Generation writes `graph_schedule.c`, `dram.bin`, and `schedule.json` with input,
kernel configuration, and output addresses. `--verify-schedule` also writes:

- `graph_schedule.s` and `graph_schedule.in`: compilation/assembly artifacts.
- `graph_schedule_*` simulator dumps, including performance counters.
- `schedule_verify.json`: comparisons against the traced BF16 PyTorch graph.
- `schedule_outputs.npz`: `result_<node>` and `reference_<node>` tensor arrays.

The complete schedule executes once, without per-layer reference injection.
Verification compares every kernel output and graph output against cosine >= 0.999,
relative L2 <= 0.02, and relative maximum error <= 0.05, and prints each result.
The command fails (exit 1) when a graph output (prediction, loss, gradient) misses a
limit. An intermediate kernel output over a limit is printed as `OVER`, repeated as a
`WARNING intermediate ...` line with the measured value, and recorded in
`schedule_verify.json`; `--strict-intermediates` makes it fatal as well.
`schedule_verify.json["passed"]` is the strict all-node verdict, `gate_passed` is what
the exit code follows. The limits themselves are the same for both. Background and the
measured AlexNetSmall seed-42 case (`relu_3`, rel_l2 0.0200424, bit-identical to
per-node validate) are in `docs/schedule_verify_relu3.md`. Scalar loss comparisons
check magnitude errors. The reference uses
lowered matmul-plus-bias semantics, as validation does, rather than the original
fused PyTorch linear operator. Prediction, loss, and parameter-gradient outputs
are all compared for backward graphs.

All intermediate checks remain enforced even if the final prediction passes.
For the default AlexNetSmall seed/scale, final relative L2 is about 0.001287, but
`relu_3` has relative L2 about 0.020042, narrowly exceeding the 0.02 limit. The
command therefore reports an accuracy failure after successfully compiling and
executing the schedule. The simulated ReLU exactly matches its simulated input's
ReLU; the difference from PyTorch is carried forward from convolution arithmetic.

Schedule regression tests (compiler and simulator required):

```bash
python3 -m pytest atalla-graph/tests/test_schedule.py -q
```

The legacy descriptor interface in `kernels/kernels.h` and the stubs in
`kernels/kernels.c` are no longer used by schedule mode.

## Standalone `.c` kernels (validate path)

`kernels/*.c` are static reference kernels (avgpool, batchnorm, gelu, gelu_tanh, upsample, sum_dim,
mse_loss, mse_loss_backward, threshold_backward, flash_sdpa_n32d32). They read their ADDR_TABLE through
`*(cfg_ptr + n)` and finish with `atalla_halt()`; `../tests/kernels/` compiles each with `atalla_cc -p -S`,
checks for stack spills, assembles with `build_compiler.py --prepacked`, runs the simulator and diffs
against a BF16 golden (`../run_kernel_tests.sh <name>`).

**Weight-load order:** `kernels/gemm.py` pushes systolic weight rows last-to-first, because `lw.vi` shifts
each vector in at column 0 (functional_sim `d3bff9d`, compiler `a9f5d529`). Use the count-down idiom
`int wi = tile_sz; while (wi > 0) { wi = wi - 1; ... }`; a `while (wi >= 0)` loop never exits on the
functional sim (`../docs/experiments/signed_branch_countdown_repro.md`).

**Packetizer:** every program is scheduled by the compiler's packetizer
(`build_compiler.compile_packetized_asm`; `ATALLA_PACKETIZER=compiler`, the default) and audited with the
compiler's `ci/packet_legality.py` plus three RTL shared-unit limits; the run prints a `Packets: ...` line
and fails the strict gate on a violating row. `ATALLA_PACKETIZER=legacy` is the sim's old `schedule_program`
(not RTL-legal, stamped as such); `compiler-compact` drops the all-NOP latency rows. See
`../docs/packet_legality.md`.

## Normalized data/layout operations

`graph.layout` defines `TensorView`, `LayoutOp`, and `lower_layout` for
`linalg.copy`, `linalg.fill`, `linalg.broadcast`, and `linalg.transpose` (the
unprefixed names are also accepted). These are executable operation descriptors
for later compiler lowering; they do not parse textual MLIR and are not yet FX
operator adapters.

A view identifies a named allocation, logical shape, scalar storage dtype,
optional **byte strides**, and a byte offset. Default strides are contiguous
row-major. Buffers are little-endian `bytes` or `bytearray`; returned buffers are
immutable bytes. Rank-zero tensors contain one scalar; zero extents produce no
writes. Negative/zero source strides and provably nonoverlapping strided outputs
are supported. Bounds, shape, permutation, and address overflow errors fail
explicitly before execution. The conservative output-layout check can reject
some unusual nonoverlapping stride combinations.

```python
from graph.layout import LayoutOp, TensorView
from layout_runtime import execute_layout

# Materialize a 2x3 u8 matrix as a 3x2 transpose.
operation = LayoutOp(
    'linalg.transpose',
    TensorView('input', (2, 3), 'u8'),
    TensorView('output', (3, 2), 'u8'),
    permutation=(1, 0),
)
result = execute_layout(operation, {
    'input': bytes([0, 1, 2, 3, 4, 5]),
    'output': bytes(6),
}, 'out/layout')
assert result.buffers['output'] == bytes([0, 3, 1, 4, 2, 5])
# Pass result.buffers into the next operation to chain actual execution values.
```

Copy requires equal shapes. Fill takes a rank-zero scalar source. Broadcast's
`dimensions` identifies **inserted output axes**: the remaining output extents
must exactly match the input shape; this is not NumPy singleton expansion.
Transpose's `permutation` is a bijection with
`output.shape[i] == input.shape[permutation[i]]` and actually moves data.

Same-dtype bit movement supports `i8/u8/i16/u16/i32/u32/i64/u64/f16/bf16/f32/f64`,
including signed zero and NaN payloads. Copy casts, sub-byte/vector/complex types
and other Linalg operations remain unsupported. No numerical conversion occurs.
Buffer names define alias identity. Source/destination overlap uses a temporary
snapshot, including in-place transpose. Unaddressed allocation bytes are preserved.

Execution compiles the ordinary `kernels/layout.c`, with all shapes, strides and
addresses in runtime configuration. The scalar C kernel gathers source bytes
then scatters to the destination; Python only prepares config, serializes input,
and reads actual simulator memory. The reported backend is `emulator`, with no
host/reference fallback. This correctness path is not a vector/DMA optimization
or hardware timing claim. The canonical simulator must include the signed-branch
comparison correction required by reverse-axis loops.

## Standalone pooling family

`PoolingOp` and `execute_pooling` provide a standalone compiled kernel boundary.
Graph `MaxPool2d` uses the NCHW max kernel through this boundary in runtime mode; the other
names remain standalone, and textual-MLIR dispatch is not implemented. Each of the 17 pooling names in the
pinned Linalg inventory has its own ordinary C source, such as
`kernels/pooling_nhwc_min.c`. The supported layouts are: NCW/NWC 1D,
NCHW/NHWC 2D, and NDHWC 3D min/max/sum where those named variants exist, plus
NWC/NHWC unsigned min/max. Each kernel fixes its reduction, physical layout and
spatial rank in C, with explicit spatial loops. Python selects that source and
supplies shapes, physical byte strides, window sizes, spatial strides, dilations
and dtype through runtime configuration. Rank and reduction are not runtime
selectors. No PPCI source changes are required.

```python
import numpy as np
from graph.layout import TensorView
from graph.pooling import PoolingOp
from pooling_runtime import execute_pooling

x = np.array([[[[3.], [-2.]]]], dtype='<f4')  # NHWC
initial = np.array([[[[10.]]]], dtype='<f4')
operation = PoolingOp(
    'linalg.pooling_nhwc_min',
    TensorView('input', x.shape, 'f32'),
    TensorView('output', initial.shape, 'f32'),
    kernel_shape=(1, 2),
)
result = execute_pooling(operation, {
    'input': x.tobytes(), 'output': initial.tobytes(),
}, 'out/pooling')
assert np.frombuffer(result.buffers['output'], dtype='<f4')[0] == -2.
```

The **existing output values participate** in reduction. To perform ordinary min
pooling, initialize output to positive infinity; max uses negative infinity and
sum uses zero. Smaller/larger explicit initial values are also respected.
The output view determines iteration extents, which must fit valid windows of
the input. There is no implicit padding. Window operand values do not contribute;
its spatial shape defines the reduction. Empty windows preserve output bits;
empty outputs perform no output writes. Batch and channel dimensions must match.

| Operation subset | Supported same input/output storage |
|---|---|
| Ordinary min/max | BF16, f16, f32, i32 |
| Unsigned min/max | u32 |
| Sum | BF16, i32, u32 |

Float extrema propagate NaNs and distinguish signed-zero ties (min selects -0,
max selects +0). BF16 sum rounds to nearest-even after **each** addition in
lexicographic window order. Integer sums wrap modulo 2^32. Mixed input/output
casts, f16/f32 sums, other widths, vectors and complex values are explicitly
unsupported. This is bounded standalone coverage, not full Linalg type support.

The API uses the existing `TensorView` byte-stride/bounds contract, including
negative/zero input strides and provably nonoverlapping strided output. When
input/output share an allocation name, C snapshots the input allocation before
writing output. Unaddressed bytes are preserved. The returned buffers contain
actual simulator values and may feed another kernel invocation.

BF16 has guarded vector paths: channel-last lanes span channels, while NCW/NCHW
lanes span width for steps one and two. Width step two uses a 64-byte C staging
buffer to gather even result lanes. Scalars handle configuration, staging,
canonical NaNs and signed-zero repair; other supported dtypes/layouts retain the
scalar path. Compiler spills remain, and simulator packet counts are not hardware
cycle measurements.

With `ATALLA_KERNEL_SOURCE=runtime`, graph `MaxPool2d` emits the complete output through
`pooling_nchw_max.c`, including widths above 32 (the default is the generated tiled kernel in
`kernels/maxpool.py` with host-side horizontal reduction). Its planner preserves batches, CHW/NCHW, rectangular kernels and
strides, padding, dilation and ceil mode. Input packing materializes negative
infinity padding, including any trailing ceil window. The runner performs no
horizontal pooling reduction, and wide tensors do not take a NumPy pooling route.
Both module and functional index-returning pooling fail explicitly: this kernel
returns values only.


## Graph GELU

With `ATALLA_KERNEL_SOURCE=runtime` (or `ATALLA_GELU_KERNEL=piecewise`, or the `piecewise`
kernel in a plan override) graph GELU executes `kernels/gelu_piecewise.c` in the simulator; the
default is the PyTorch BF16 reference, and `horner` / `tanh` select the older sources. Module and
functional calls preserve `approximate="none"` or `"tanh"`, with separate
coefficient tables for the erf and tanh references. Four centered cubic intervals
use vector arithmetic, evaluating the CDF ratio near zero and the small tail
correction elsewhere to reduce cancellation. Finite tails beyond magnitude four
use identity/signed-zero limits. The implementation is a numerical approximation,
not bit-exact PyTorch GELU. Signed zeros, NaNs and infinities are covered, including
the erf reference's extreme positive overflow ordering.

Python packs BF16 input, padded DMA tiles and constant coefficients; it does not
compute execution GELU outputs. Logical output sizes include scalar, empty and
partial tiles. FP32 coefficient words are read through four-byte union storage
because ordinary C `float` storage is BF16-sized in the current frontend.
The older Horner/tanh sources remain available for standalone experiments.

GELU reporting `emulator` does not mean every graph operation is compiled. The
validated flash ViT still has one explicit NumPy broadcast add. Simulator packets
and static spill counts are not hardware-cycle or end-to-end speedup measurements.


## Standalone depthwise convolution

`DepthwiseOp` and `execute_depthwise` run dedicated ordinary-C kernels for these
non-quantized named subsets. Each name has its own entry point and layout-specific loops. Identical byte
access, BF16 rounding and scalar multiply/add helpers live in
`kernels/depthwise_common.h`; Python shares validation, allocation and runtime
configuration. The compilation wrapper supplies the kernel include directory.
For manual compilation, pass `-I atalla-graph/kernels`; moving a C source also
requires the shared header.

| Spatial rank | Channel-first | Channel-last | Explicit multiplier |
|---|---|---|---|
| 1D | `depthwise_conv_1d_ncw_cw` | `depthwise_conv_1d_nwc_wc` | `depthwise_conv_1d_nwc_wcm` |
| 2D | `depthwise_conv_2d_nchw_chw` | `depthwise_conv_2d_nhwc_hwc` | `depthwise_conv_2d_nhwc_hwcm` |
| 3D | `depthwise_conv_3d_ncdhw_cdhw` | `depthwise_conv_3d_ndhwc_dhwc` | `depthwise_conv_3d_ndhwc_dhwcm` |

Input, filter and initialized output must have matching BF16 or i32 storage.
BF16 rounds each product and each addition separately; i32 arithmetic wraps
modulo32. Spatial steps and dilations are runtime metadata. Output windows must
fit the input; there is no implicit padding. Empty reductions preserve initial
output bits, and empty outputs write nothing. TensorViews support byte strides,
negative input/filter strides and nonoverlapping strided output. The C kernel
snapshots either operand when it aliases output, before any writes.

The basic BF16 vector paths span contiguous channels, multiplier lanes, or output
width for channel-first width step one. Other strides/alignment and i32 use scalar
C arithmetic. This boundary never substitutes a NumPy/PyTorch numerical result.
It does not implement FX/textual-MLIR dispatch, quantized zero points, mixed dtype
casts or other arithmetic dtypes. Compiler spills remain; no hardware-cycle
performance claim is made.

The pinned 3D multiplier YAML has a five-axis output shape map but a six-axis
static indexing map. This standalone contract follows the explicit indexing map:
output is `N,D,H,W,C,M`. This is a documented numerical subset, not a claim that
the inconsistent pinned declaration has been integrated into a textual compiler.

```python
import numpy as np
from graph.layout import TensorView
from graph.depthwise import DepthwiseOp
from depthwise_runtime import execute_depthwise

x = np.array([[[2], [3]]], dtype='<i4')
w = np.array([[4], [5]], dtype='<i4')
y = np.array([[[1]]], dtype='<i4')
op = DepthwiseOp(
    'linalg.depthwise_conv_1d_nwc_wc',
    TensorView('input', x.shape, 'i32'),
    TensorView('filter', w.shape, 'i32'),
    TensorView('output', y.shape, 'i32'),
)
result = execute_depthwise(op, {
    'input': x.tobytes(), 'filter': w.tobytes(), 'output': y.tobytes(),
}, 'out/depthwise')
assert np.frombuffer(result.buffers['output'], dtype='<i4')[0] == 24
```


## Kernel sources and branch boundaries

Two kernel sources live side by side, selected by `ATALLA_KERNEL_SOURCE` (`kernels/common.py`):

| | `generated` (default) | `runtime` |
|---|---|---|
| add / mul / relu / GEMM / softmax (rows <= 32) / LayerNorm | Python generators, dimensions as literals | standalone `add.c`, `mul.c`, `relu.c`, `gemm.c`, `softmax.c`, `layernorm.c`; dimensions in config memory (`kernels/common.py::*_params`) |
| GEMM schedules (`ATALLA_GEMM_SCHEDULE`), wide-row softmax | yes | generated kernel is used when a schedule is passed explicitly / for rows > 32 |
| Graph `MaxPool2d` | tiled `kernels/maxpool.py`, horizontal max in the runner; padding, dilation and ceil mode rejected | `pooling_nchw_max.c`; batch, padding, dilation, ceil mode, no host reduction |
| Graph GELU | PyTorch BF16 reference unless `ATALLA_GELU_KERNEL` is set | `gelu_piecewise.c` |
| Chained validation of a node with no kernel | recorded as passthrough and reported in `COVERAGE` (`--strict-coverage` fails) | alias / dtype copy / ones-like run on the host; anything else raises |
| Schedule mode | yes | no: `--mode schedule` refuses, `--mode both` runs validate and skips the schedule step |

`atalla-linalg-kernels` introduced the runtime kernels, the layout, pooling and depthwise
families and the strict forward contract; `close/fa26-final` introduced backward capture,
`--training`, the single-program schedule, the GEMM schedules and the packet-legality audit.
After the merge both are present in one runner. `load_model` returns
`(model, example_input, expected_output)` and the CLI accepts `--training`; the forward-only
loader and CLI of `atalla-linalg-kernels` (two-tuple, no `--training`) no longer exist.
Reduction, loss and gradient C kernels remain available as standalone numerical primitives
and are also used by the training graph pipeline.
