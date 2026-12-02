"""Unified pipeline: PyTorch model -> Atalla schedule + emulator validation.

Uses the graph front-end (lower_linear_modules, tile planning) with the shared
kernel back-end (c_emitter, build_compiler, functional_sim).

Modes:
    schedule  — emit an AtallaC program using available forward/backward kernels
    validate  — per-node compile + emulate + compare vs PyTorch
    both      — do both

Usage:
    python run_graph.py --model basic --mode both
    python run_graph.py --model alexnet_small --mode validate --scale 0.01
    python run_graph.py --model basic --mode validate --metrics-json poster_metrics.json
    python run_graph.py --model alexnet_small --mode validate --validate-inputs oracle
    python run_graph.py --model layernorm_smoke --mode validate --validate-inputs oracle
    python run_graph.py --model vit_micro --mode validate --validate-inputs oracle
    python run_graph.py --model vit_micro --mode validate --layer-metrics-csv out/graph/layers.csv
    python plot_graph_layer_packet_share.py --csv out/graph/vit_micro_layer_metrics.csv
    python run_graph.py --model gpt2_block --mode both --seed 0        # GPT-2 block (issue #66)
    ATALLA_GELU_KERNEL=horner python run_graph.py --model gpt2_mlp --mode validate  # GELU on emulator
    ATALLA_SDPA_FLASH=1 python run_graph.py --model vit_micro --mode validate       # flash trial

Env knobs: --seed (torch+numpy, before load_model); ATALLA_SDPA_FLASH (vit_micro fused
attention), ATALLA_GELU_KERNEL=horner|tanh (emit_gelu on emulator), ATALLA_FFN_ADD_NUMPY=0
(force AtallaC add above 1024 elems; multi-tile add kernel currently wrong, see
docs/model_baselines_notes.md), ATALLA_GEMM_SCHEDULE=baseline|double_buffer (tiled GEMM
schedule, docs/experiments/gemm_double_buffer_2026-11.md).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, FrozenSet, Optional, Set

import numpy as np
import torch
import torch.nn as nn
from torch.fx import GraphModule, Tracer, symbolic_trace
from torch.fx.passes.shape_prop import ShapeProp

_FUNC_SIM = Path(os.environ.get("ATALLA_SIM_PATH", ""))
if not (_FUNC_SIM / "src").exists():
    _models_dir = Path(__file__).resolve().parents[1]
    _ws_dir = Path(__file__).resolve().parents[2]
    for cand in (_models_dir / "functional_sim", _ws_dir / "atalla-functional-sim", _ws_dir / "functional_sim"):
        if (cand / "src").exists():
            _FUNC_SIM = cand
            break
if str(_FUNC_SIM) not in sys.path:
    sys.path.insert(0, str(_FUNC_SIM))

from src.functional_sim import run as run_emulator
from src.misc.instruction_retire import RETIRED_BUCKET_NAMES
from src.misc.memory import Memory
from src.components.scalar_register_file import ScalarRegisterFile, mask_register_file
from src.components.vector_register_file import VectorRegisterFile
from src.components.execute import ExecuteUnit
from src.components.scpad import Scratchpad

from graph.lower_modules import lower_linear_modules
from graph.backward import capture_backward
from graph.fx_capture import normalize_ops, get_node_shape
from graph.tile_planner import plan_tiles
from graph.overrides import (
    PlanOverrides, load_overrides, apply_global_env, apply_node_overrides, resolve_backend,
    BackendDecision, snapshot_env, restore_env,
)
from model.atalla_ops import AtallaSdpa
from scripts.generate_schedule import write as write_schedule
from codegen.kernel_schedule import schedule_issues
from codegen.schedule_ops import op_for
from codegen.c_emitter import (
    emit_node, render_in_file, compile_and_assemble, LayerEmission, _to_bf16_array,
    crop_padded_result,
    has_emitter,
    _runtime_kernels,
)
from codegen import packet_legality as _pl
from codegen.dram_builder import extract_input_data
from graph.layer_metrics_csv import write_layer_metrics_csv, write_template_summary_csv


# Output cosine a run must exceed to count as RELAXED PASS when the strict
# end-to-end gate is switched off (--relaxed-end) or not applicable (oracle).
RELAXED_MIN_COS = 0.95

DEFAULT_KERNEL_BUNDLE_OPS: FrozenSet[str] = frozenset(
    {"conv", "relu", "maxpool", "matmul", "add", "layernorm", "gelu"}
)

# Ops that run in the emulator; oracle mode refreshes activations from PyTorch refs before emit.
_EMU_ATALLA_OPS: FrozenSet[str] = frozenset(
    {
        "conv",
        "relu",
        "maxpool",
        "matmul",
        "add",
        "mul",
        "layernorm",
        "gelu",
        "atalla_sdpa",
        "softmax", "maxpool", "sum_dim", "threshold_backward",
        "mse_loss", "mse_loss_backward", "aten.sum.dim_IntList",
        "aten.threshold_backward.default", "aten.mse_loss.default",
        "aten.mse_loss_backward.default",
    }
)


class _AtallaLeafTracer(Tracer):
    """Keep AtallaSdpa as one FX node (fused attention); trace other submodules as usual."""

    def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
        return isinstance(m, AtallaSdpa)


def bf16_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def _run_emulator(in_file: str, out_dir: str, tag: str):
    mem = Memory(in_file)
    sregs = ScalarRegisterFile()
    mregs = mask_register_file()
    vregs = VectorRegisterFile()
    SP0 = Scratchpad(slots_per_bank=32)
    SP1 = Scratchpad(slots_per_bank=32)
    EU = ExecuteUnit()

    max_data_addr = max(mem.data_mem.keys()) if mem.data_mem else 0
    stack_base = ((max_data_addr + 0x1000) & ~0xFFF) + 0x1000
    sregs.write(2, stack_base)
    # x33-64/-128 vector spills must not alias the frame (sdma_ctl_* live near x8+72).
    sregs.write(33, stack_base + 0x1000)
    os.makedirs(out_dir, exist_ok=True)
    prefix = f"{out_dir}/{tag}"

    run_emulator(
        mem, sregs, mregs, vregs, SP0, SP1, EU, 0, 4,
        f"{prefix}_mem.out",
        f"{prefix}_sregs.out",
        f"{prefix}_vregs.out",
        f"{prefix}_mregs.out",
        f"{prefix}_sp0.out",
        f"{prefix}_sp1.out",
        f"{prefix}_perf.out",
    )
    return mem, EU


def _cpu_seconds() -> float:
    """User + system CPU seconds of this process and its finished children."""
    try:
        import resource
        a = resource.getrusage(resource.RUSAGE_SELF)
        b = resource.getrusage(resource.RUSAGE_CHILDREN)
        return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime
    except Exception:  # noqa: BLE001  (resource is POSIX-only)
        return time.process_time()


def _read_bf16(mem: Memory, addr: int, count: int) -> np.ndarray:
    """Read ``count`` BF16 values from byte ``addr`` (packed two per 32-bit word in .data)."""
    result = np.zeros(count, dtype=np.float32)
    for i in range(count):
        bits = mem.read_bf16_le(addr + i * 2)
        result[i] = bf16_to_f32(bits)
    return result


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.flatten(), b.flatten()
    an, bn = np.linalg.norm(af), np.linalg.norm(bf)
    if an == 0 or bn == 0:
        return 1.0 if an == bn == 0 else 0.0
    return float(np.clip(np.dot(af / an, bf / bn), -1.0, 1.0))


def _nz_count(a: np.ndarray, eps: float = 1e-8) -> int:
    return int(np.count_nonzero(np.abs(a) > eps))


def _apply_oracle_inputs(
    activation_cache: Dict[str, np.ndarray],
    ref_activations: Dict[str, np.ndarray],
) -> None:
    """Overwrite cache with PyTorch activations so each kernel sees matched inputs."""
    for name, arr in ref_activations.items():
        activation_cache[name] = np.asarray(arr, dtype=np.float32).copy()


def _execute_host_tensor_op(node, activation_cache):
    """Execute supported bookkeeping on actual values, without golden inputs.

    NumPy stores BF16 values as FP32; PyTorch performs the requested dtype
    conversion (including BF16 rounding) before converting back for storage.
    """
    first = node.args[0]
    data = activation_cache[first.name]
    if node.target == torch.ops.aten.alias.default:
        return data
    tensor = torch.from_numpy(np.asarray(data))
    metadata = first.meta.get("tensor_meta")
    if metadata is not None:
        tensor = tensor.to(dtype=metadata.dtype)
    result = node.target(tensor, *node.args[1:], **node.kwargs)
    if result.device.type != "cpu":
        raise NotImplementedError(f"Host operation {node.name} requires CPU storage")
    if result.dtype == torch.bfloat16:
        result = result.float()
    return result.detach().numpy().copy()


def _layer_compare_metrics(
    ref: np.ndarray, result: np.ndarray, eps: float = 1e-12
) -> Dict[str, float]:
    """Compare ref vs result: cos (direction-only), abs errors, rel ℓ₂, rel max error."""
    rf = np.asarray(ref, dtype=np.float64)
    ef = np.asarray(result, dtype=np.float64)
    if rf.shape != ef.shape:
        raise ValueError(f"Comparison shape mismatch: ref={rf.shape}, result={ef.shape}")
    if not np.all(np.isfinite(rf)) or not np.all(np.isfinite(ef)):
        raise ValueError("Cannot compare non-finite reference or computed values")
    rf, ef = rf.flatten(), ef.flatten()
    n = len(rf)
    if n == 0:
        return {
            "cos_sim": 1.0,
            "max_abs_error": 0.0,
            "mean_abs_error": 0.0,
            "rmse": 0.0,
            "rel_l2_error": 0.0,
            "ref_max_abs": 0.0,
            "rel_max_abs_error": 0.0,
        }
    diff = ef - rf
    ref_norm = float(np.linalg.norm(rf))
    err_norm = float(np.linalg.norm(diff))
    ref_max_abs = float(np.max(np.abs(rf)))
    max_abs = float(np.max(np.abs(diff)))
    return {
        "cos_sim": _cos_sim(rf, ef),
        "max_abs_error": max_abs,
        "mean_abs_error": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "rel_l2_error": float(err_norm / (ref_norm + eps)),
        "ref_max_abs": ref_max_abs,
        "rel_max_abs_error": float(max_abs / (ref_max_abs + eps)),
    }


def _compare_gradients(gradient_nodes: Dict, references: Dict, results: Dict) -> tuple:
    """Compare each used gradient and return all metrics plus the worst cosine."""
    gradient_metrics = {}
    worst = None
    for name, node in gradient_nodes.items():
        if node is None:  # Unused trainable parameter.
            gradient_metrics[name] = None
            continue
        metrics = _layer_compare_metrics(references[node.name], results[node.name])
        gradient_metrics[name] = metrics
        if worst is None or metrics["cos_sim"] < worst["cos_sim"]:
            worst = {"name": name, **metrics}
    return gradient_metrics, worst


def _aggregate_kernel_metrics(kernel_metrics: list) -> Dict:
    """Roll up poster / roofline metrics across all emulated layers."""
    emus = [k for k in kernel_metrics if k.get("backend") == "emulator"]
    tot_pkt = sum(int(k.get("sched_packets", 0)) for k in emus)
    tot_slot = sum(int(k.get("sched_slots_filled", 0)) for k in emus)
    tot_bl = sum(int(k.get("bytes_loaded", 0)) for k in emus)
    tot_bw = sum(int(k.get("bytes_written", 0)) for k in emus)
    tot_bl0 = sum(int(k.get("bytes_loaded_sp0", 0)) for k in emus)
    tot_bl1 = sum(int(k.get("bytes_loaded_sp1", 0)) for k in emus)
    tot_bs0 = sum(int(k.get("bytes_stored_sp0", 0)) for k in emus)
    tot_bs1 = sum(int(k.get("bytes_stored_sp1", 0)) for k in emus)
    tot_flops = sum(float(k.get("flops_total", 0.0)) for k in emus)
    emu_pkts = sum(
        int(
            k.get("packets_executed", k.get("packets", 0)),
        )
        for k in emus
    )
    emu_ins = sum(
        int(
            k.get("instructions_executed", k.get("instructions", 0)),
        )
        for k in emus
    )
    emu_pkts_non_nop = sum(
        int(k.get("packets_executed_non_nop", k.get("packets_executed", k.get("packets", 0))))
        for k in emus
    )
    mem_b = tot_bl + tot_bw
    hist: Counter = Counter()
    for k in emus:
        for sk, sv in k.get("sched_slot_histogram", {}).items():
            hist[int(sk)] += int(sv)
    n_empty_pkt = int(hist.get(0, 0))
    n_nonempty_pkt = tot_pkt - n_empty_pkt
    return {
        "emulated_layer_count": len(emus),
        # Includes empty scheduled packets (padding / alignment) in the denominator.
        "aggregate_static_slot_efficiency": (tot_slot / (tot_pkt * 4.0)) if tot_pkt else 0.0,
        # Excludes zero-fill packets — closer to “how full are packets that actually issue work”.
        "aggregate_static_slot_efficiency_nonempty": (
            (tot_slot / (n_nonempty_pkt * 4.0)) if n_nonempty_pkt else 0.0
        ),
        "aggregate_dynamic_slot_efficiency": (emu_ins / (emu_pkts * 4.0)) if emu_pkts else 0.0,
        "total_sched_packets": tot_pkt,
        "total_sched_slots_filled": tot_slot,
        "total_emu_packets": emu_pkts,
        # Executed packets that carry an instruction (total_emu_packets minus executed stall rows).
        "total_emu_packets_non_nop": emu_pkts_non_nop,
        "total_emu_instructions_retired": emu_ins,
        "total_bytes_loaded": tot_bl,
        "total_bytes_written": tot_bw,
        "total_bytes_loaded_sp0": tot_bl0,
        "total_bytes_loaded_sp1": tot_bl1,
        "total_bytes_stored_sp0": tot_bs0,
        "total_bytes_stored_sp1": tot_bs1,
        "total_bytes_memory_traffic": mem_b,
        "total_flops": tot_flops,
        "aggregate_arithmetic_intensity": (tot_flops / mem_b) if mem_b > 0 else 0.0,
        "aggregate_sched_slot_histogram": {str(k): v for k, v in sorted(hist.items())},
        "sched_packets_empty": n_empty_pkt,
        "sched_packets_nonempty": n_nonempty_pkt,
        **{
            f"total_dyn_retired_{b}": sum(
                int(k.get(f"dyn_retired_{b}", 0)) for k in emus
            )
            for b in RETIRED_BUCKET_NAMES
        },
    }


# ── Progress stream (bench/ui/API_CONTRACT.md section A) ─────────────────────

def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    return str(o)


class ProgressWriter:
    """Append one JSON object per line to *path*, flushed after every event.

    Events: start / node_start / node_done / done / error. ``current_node`` tracks the
    node being executed so ``main`` can attribute a crash in its ``error`` event.
    """

    def __init__(self, path: Optional[str]):
        self.path = path
        self._fh = None
        self.current_node: Optional[str] = None
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(path, "a", encoding="utf-8")

    def emit(self, event: str, **fields) -> None:
        if self._fh is None:
            return
        rec = {"event": event, **fields, "ts": time.time()}
        self._fh.write(json.dumps(rec, default=_json_default) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def _progress_backend(dec: BackendDecision) -> str:
    """Contract A label for a node event (graph nodes count as passthrough)."""
    return "passthrough" if dec.backend == "graph" else dec.backend


def _node_event_fields(index: int, node, dec: BackendDecision) -> Dict:
    shape = get_node_shape(node)
    return {
        "index": index,
        "name": node.name,
        "op": node.meta.get("atalla_op") or node.op,
        "backend": _progress_backend(dec),
        "shape": list(shape) if shape is not None else None,
    }


def _null_metrics() -> Dict:
    return {k: None for k in ("cos", "rel_l2", "rel_max", "sched_packets", "packets",
                              "instructions", "bytes_loaded", "bytes_written", "flops")}


def _km_to_progress(km: Optional[Dict]) -> Dict:
    m = _null_metrics()
    if not km:
        return m
    m["cos"] = km.get("cos_sim")
    m["rel_l2"] = km.get("rel_l2_error")
    m["rel_max"] = km.get("rel_max_abs_error")
    if km.get("backend") == "emulator":
        m["sched_packets"] = km.get("sched_packets")
        m["packets"] = km.get("packets")
        m["instructions"] = km.get("instructions")
        m["bytes_loaded"] = km.get("bytes_loaded")
        m["bytes_written"] = km.get("bytes_written")
        m["flops"] = km.get("flops_total")
    return m


def graph_decisions(gm, overrides: Optional[PlanOverrides] = None) -> Dict[str, BackendDecision]:
    """``resolve_backend`` for every node of *gm* (the one decision shared with inspect)."""
    ov = overrides if overrides is not None else gm.meta.get("plan_overrides")
    out: Dict[str, BackendDecision] = {}
    for node in gm.graph.nodes:
        op = node.meta.get("atalla_op")
        out[node.name] = resolve_backend(node, node.meta.get("tile_config"), has_emitter(op), ov)
    return out


def _count_compute(decisions: Dict[str, BackendDecision]) -> int:
    return sum(1 for d in decisions.values() if d.backend in ("emulator", "numpy", "skip"))


def _eval_node_reference(node, gm, activation_cache: Dict[str, np.ndarray],
                         ref_activations: Dict[str, np.ndarray]) -> np.ndarray:
    """Chained NumPy/PyTorch evaluation of one FX node from cached inputs (BF16 semantics).

    Falls back to the PyTorch reference activation when the node cannot be re-evaluated.
    """
    from torch.fx.node import map_arg

    def _to_t(a):
        if isinstance(a, torch.fx.Node):
            if a.name not in activation_cache:
                raise KeyError(a.name)
            v = np.asarray(activation_cache[a.name], dtype=np.float32)
            return torch.from_numpy(np.ascontiguousarray(v)).to(torch.bfloat16)
        return a

    try:
        args = map_arg(node.args, _to_t)
        kwargs = map_arg(node.kwargs, _to_t)
        if node.op == "call_function":
            out = node.target(*args, **kwargs)
        elif node.op == "call_method":
            out = getattr(args[0], node.target)(*args[1:], **kwargs)
        elif node.op == "call_module":
            out = gm.get_submodule(node.target)(*args, **kwargs)
        else:
            raise ValueError(node.op)
        if not isinstance(out, torch.Tensor):
            raise TypeError(type(out))
        return out.detach().float().cpu().numpy()
    except Exception:
        if node.name in ref_activations:
            return np.asarray(ref_activations[node.name], dtype=np.float32)
        raise


def _eval_alias_like(node, activation_cache: Dict[str, np.ndarray]) -> Optional[np.ndarray]:
    """Value of an arithmetic-free op (alias, clone, dtype cast, ones_like) from chained inputs.

    Returns None when the op is anything else or its input is not cached, so the caller
    falls back to (and reports) reference passthrough.
    """
    kind = op_for(node)
    if kind not in ("detach", "contiguous", "cast", "ones_like"):
        return None
    if not node.args or not isinstance(node.args[0], torch.fx.Node):
        return None
    src = activation_cache.get(node.args[0].name)
    if src is None:
        return None
    src = np.asarray(src)
    meta = node.meta.get("tensor_meta")
    out_dtype = getattr(meta, "dtype", None)
    out_shape = tuple(getattr(meta, "shape", src.shape))
    if out_shape != tuple(src.shape):
        return None
    if kind == "ones_like":
        return np.ones(src.shape, dtype=np.float32)
    if kind == "cast":
        if out_dtype == torch.bfloat16:
            return torch.from_numpy(np.ascontiguousarray(src, dtype=np.float32)).bfloat16().float().numpy()
        if out_dtype != torch.float32:
            return None
        return src.astype(np.float32, copy=True)
    return src.copy()


# ── Front-end: shared across modes ──────────────────────────────────────────

def build_graph(model: nn.Module, example_input: torch.Tensor,
                verbose: bool = True, *, include_backward: bool = False,
                example_target: Optional[torch.Tensor] = None,
                loss_fn=None, overrides=None):
    """Trace → lower → optional loss/backward → shapes → normalize → tiles.

    Forward-only calls are unchanged. With include_backward=True, provide a
    target tensor and a scalar loss_fn(prediction, target). The returned graph
    takes (x, target) and returns (prediction, FP32 loss, named BF16 gradients).
    Weights remain graph attributes. Model mode stays eval, as in inference.
    New operators are retained for future kernel implementation.

    ``overrides`` (path / dict / PlanOverrides / None -> ``ATALLA_PLAN_OVERRIDES``): the
    ``global`` knobs are written to the env *before* ``plan_tiles`` (override file wins),
    per-node overrides are pushed into the tile params afterwards, and the parsed object is
    kept in ``gm.meta['plan_overrides']`` for ``run_validate`` / ``run_schedule`` / inspect.
    """
    if include_backward and (example_target is None or loss_fn is None):
        raise ValueError("include_backward requires example_target and loss_fn")
    ov = load_overrides(overrides)
    env_snapshot = snapshot_env()
    override_env = apply_global_env(ov)
    model = model.bfloat16().eval()
    example_bf16 = example_input.bfloat16()

    if verbose:
        print("FX trace + lower modules...")
    if any(isinstance(m, AtallaSdpa) for m in model.modules()):
        fx_tr = _AtallaLeafTracer()
        graph = fx_tr.trace(model)
        gm = GraphModule(model, graph)
    else:
        gm = symbolic_trace(model)
    gm = lower_linear_modules(gm)

    if include_backward:
        if verbose:
            print("Capture forward + loss + backward...")
        gm = capture_backward(gm, model, example_bf16, example_target, loss_fn)

    if verbose:
        print("Shape propagation...")
    if include_backward:
        ShapeProp(gm).propagate(example_bf16, example_target)
    else:
        ShapeProp(gm).propagate(example_bf16)

    if verbose:
        print("Normalize ops + plan tiles...")
    gm = normalize_ops(gm)
    try:
        gm = plan_tiles(gm)  # planner records gelu method / sdpa flash / add threshold in tile params
    finally:
        restore_env(env_snapshot)  # keep in-process callers (inspect server) stateless
    apply_node_overrides(gm, ov)
    gm.meta["plan_overrides"] = ov
    gm.meta["override_env"] = override_env
    return gm


# ── Schedule mode ────────────────────────────────────────────────────────────

def run_schedule(gm, example_input: torch.Tensor, out_dir: str,
                 verbose: bool = True, *, verify: bool = False,
                 expected_output: Optional[torch.Tensor] = None,
                 progress: Optional[ProgressWriter] = None,
                 model_name: Optional[str] = None,
                 strict_intermediates: bool = False) -> str:
    """Emit connected validation kernels, their DRAM image, and an I/O manifest.

    With *verify*, the command fails when a graph output (prediction, loss, gradient)
    misses the strict thresholds. Intermediate kernel outputs over the same thresholds
    are printed and recorded as warnings unless *strict_intermediates* is set, which
    restores the all-node gate (``report["passed"]``).

    With *progress*, node events carry the planned backend (no metrics) so the UI can
    show the same call graph it will see in validate mode.
    """
    if _runtime_kernels():
        # The single-program schedule (codegen/kernel_schedule.py) composes the bodies
        # of the generated kernels and bakes every dimension into one program; the
        # standalone runtime-configured kernels each read one config table and cannot
        # be chained that way.
        raise ValueError(
            "schedule mode is built from the generated kernels: unset ATALLA_KERNEL_SOURCE "
            "(or set it to 'generated'), or run --mode validate with the runtime kernels"
        )
    progress = progress or ProgressWriter(None)
    t0 = time.time()
    nodes = list(gm.graph.nodes)
    decisions = graph_decisions(gm)
    progress.emit("start", model=model_name, mode="schedule", total_nodes=len(nodes),
                  compute_nodes=_count_compute(decisions))
    placeholders = [node for node in gm.graph.nodes if node.op == "placeholder"]
    if gm.meta.get("include_backward"):
        if expected_output is None:
            raise ValueError("Backward schedule requires expected_output for target")
        placeholder_data = {"x": example_input.bfloat16().clone(), "target": expected_output}
    elif len(placeholders) != 1:
        raise ValueError("Forward schedule requires exactly one input placeholder")
    else:
        placeholder_data = {placeholders[0].target: example_input.bfloat16().clone()}
    schedule = write_schedule(gm, out_dir, placeholder_data)
    c_code = schedule.source
    out_path = f"{out_dir}/graph_schedule.c"
    if verbose:
        print(f"\nSchedule: {len(c_code.splitlines())} lines, "
              f"{len(schedule.manifest['kernels'])} AtallaC kernels -> {out_path}")
        for index, kernel in enumerate(schedule.manifest["kernels"], 1):
            output = kernel["output"]
            def format_output(value):
                if value is None:
                    return "None"
                if isinstance(value, list):
                    return "(" + ", ".join(format_output(child) for child in value) + ")"
                return f"{tuple(value['shape'])} at 0x{value['address']:X}"
            print(f"  {index:2}. {kernel['node']}: {kernel['operation']} -> "
                  f"{kernel['function']}() "
                  f"[kernels/{kernel['source']}, output={format_output(output)}]")
            for function in kernel.get("functions", [])[1:]:
                print(f"      then {function}()")
        print(f"  Memory image: {out_dir}/dram.bin; I/O addresses: {out_dir}/schedule.json")
    coverage = schedule_coverage(gm, schedule)
    print("  " + _format_schedule_coverage(coverage), flush=True)
    if verify:
        report = verify_schedule(schedule, gm, example_input, out_dir, verbose=verbose,
                                 expected_output=expected_output, coverage=coverage,
                                 strict_intermediates=strict_intermediates)
        if report["packet_legality_failures"]:
            raise ScheduleAccuracyError(
                "Schedule compiled and ran, but its packets are not RTL-legal: "
                + "; ".join(report["packet_legality_failures"])
                + f"; see {out_dir}/schedule_verify.json")
        if not report["gate_passed"]:
            failed = (report["output_failures"]
                      + (report["intermediate_failures"] if strict_intermediates else []))
            raise ScheduleAccuracyError(
                f"Schedule compiled and ran, but accuracy checks failed for {', '.join(failed)} "
                f"(gate: {report['gate']}); see {out_dir}/schedule_verify.json")
    for index, node in enumerate(nodes):
        if node.op == "output":
            continue
        fields = _node_event_fields(index, node, decisions[node.name])
        progress.current_node = node.name
        progress.emit("node_start", **fields)
        progress.emit("node_done", **fields, **_null_metrics(), elapsed_s=0.0)
    progress.current_node = None
    progress.emit("done", final_cosine=None, rel_l2=None, rel_max=None, strict_pass=None,
                  elapsed_s=time.time() - t0, schedule_path=out_path,
                  kernel_calls=len(schedule.manifest["kernels"]))
    return c_code


class ScheduleAccuracyError(RuntimeError):
    """The single-program schedule ran but missed the accuracy gate."""


_SCHEDULE_HOST_FREE_KINDS = ("layout", "alias", "tuple alias", "dtype conversion",
                             "constant initialization")


def schedule_coverage(gm, schedule) -> Dict:
    """Where each operator of a single-program schedule executes.

    Every operator runs inside the simulated program: either as an AtallaC kernel
    call or as in-program DMA copies / buffer aliases (layout, cast, tuple select).
    Nothing is evaluated on the host and no reference value is written to DRAM, so
    ``host_numpy`` and ``passthrough`` are zero by construction (``build_schedule``
    raises for an operator without an adapter).
    """
    kernel_nodes = {k["node"] for k in schedule.manifest["kernels"]}
    kernels: Counter = Counter()
    in_program: Counter = Counter()
    for node in gm.graph.nodes:
        if node.op in ("placeholder", "get_attr", "output"):
            continue
        op = op_for(node) or str(node.target)
        if node.name in kernel_nodes:
            kernels[op] += 1
        else:
            in_program[op] += 1
    return {
        "mode": "schedule",
        "operators": sum(kernels.values()) + sum(in_program.values()),
        "emulated_kernels": sum(kernels.values()),
        "in_program_layout": sum(in_program.values()),
        "host_numpy": 0,
        "passthrough": 0,
        "kernel_ops": dict(kernels),
        "in_program_layout_ops": dict(in_program),
    }


def schedule_gate(comparisons: Dict, output_names: list, strict_intermediates: bool = False) -> Dict:
    """Pass/fail verdicts for a verified schedule.

    ``passed``: every comparison within the strict thresholds (unchanged meaning).
    ``outputs_passed``: every graph output within them. ``gate_passed`` is the exit
    criterion: graph outputs by default, all nodes with *strict_intermediates*.
    A comparison that could not be made (shape/read ``error``) always fails the gate:
    that is a broken program, not rounding.
    """
    all_passed = bool(comparisons) and all(c["passed"] for c in comparisons.values())
    output_failures = [n for n in output_names if not comparisons[n]["passed"]]
    output_failures += [n for n, c in comparisons.items()
                        if "error" in c and n not in output_failures]
    intermediate_failures = [n for n, c in comparisons.items()
                             if not c["passed"] and n not in output_failures]
    outputs_passed = bool(output_names) and not output_failures
    return {
        "passed": all_passed,
        "outputs_passed": outputs_passed,
        "gate": "all nodes" if strict_intermediates else "graph outputs",
        "gate_passed": all_passed if strict_intermediates else outputs_passed,
        "output_failures": output_failures,
        "intermediate_failures": intermediate_failures,
    }


def _format_schedule_coverage(c: Dict) -> str:
    layout = ", ".join(f"{op} x{n}" for op, n in sorted(c["in_program_layout_ops"].items())) or "none"
    return (f"COVERAGE (schedule): {c['operators']} operators = {c['emulated_kernels']} AtallaC kernels "
            f"+ {c['in_program_layout']} in-program layout/alias steps [{layout}]; "
            f"host NumPy {c['host_numpy']}, passthrough {c['passthrough']}")


def verify_schedule(schedule, gm, example_input: torch.Tensor, out_dir: str,
                    verbose: bool = True, *, expected_output: Optional[torch.Tensor] = None,
                    coverage: Optional[Dict] = None,
                    strict_intermediates: bool = False) -> Dict:
    """Compile and run the whole program once, then compare retained buffers.

    Reference tensors are computed separately and never injected into simulator
    memory. All copies, kernel calls, and intermediate values run on the simulator.

    The report keeps the strict all-node result in ``passed`` (every kernel output and
    graph output within thresholds). ``outputs_passed`` covers graph outputs only
    (prediction, loss, gradients); ``intermediate_failures`` names kernel outputs that
    are not graph outputs and miss a threshold. ``gate_passed`` is what the CLI exits
    on: ``outputs_passed`` by default, ``passed`` with *strict_intermediates*. The
    thresholds are the same for both; nothing is loosened, intermediates over the
    threshold are reported with their exact numbers (see docs/schedule_verify_relu3.md).
    """
    if verbose:
        print("\nCompile schedule: AtallaC -> PPCI assembly -> scheduled .in", flush=True)
    emission = schedule.emission()
    compile_and_assemble(emission, out_dir, "graph_schedule")
    in_path = Path(out_dir) / "graph_schedule.in"
    in_path.write_text(render_in_file(emission))
    if verbose:
        print("Run complete schedule in functional simulator...", flush=True)
    start = time.time()
    memory, _ = _run_emulator(str(in_path), out_dir, "graph_schedule")
    simulation_seconds = time.time() - start

    references = {}

    class ReferenceInterpreter(torch.fx.Interpreter):
        def run_node(self, node):
            result = super().run_node(node)
            def save(value, path=()):
                if isinstance(value, torch.Tensor):
                    name = node.name + "".join(f"[{i}]" for i in path)
                    references[name] = value.detach().cpu().to(
                        torch.int64 if value.dtype == torch.int64 else torch.float32).numpy().copy()
                elif isinstance(value, (tuple, list)):
                    for index, child in enumerate(value):
                        save(child, (*path, index))
            save(result)
            return result

    with torch.no_grad():
        inputs = (example_input.bfloat16(),)
        if gm.meta.get("include_backward"):
            if expected_output is None:
                raise ValueError("Backward schedule verification requires expected_output")
            inputs += (expected_output,)
        ReferenceInterpreter(gm).run(*inputs)

    thresholds = {"cos_min": 0.999, "rel_l2_max": 0.02, "relmax_max": 0.05}
    comparisons = {}
    arrays = {}

    def compare(descriptor):
        if descriptor is None:
            return {"passed": True}
        if isinstance(descriptor, list):
            children = [compare(child) for child in descriptor]
            return {"passed": all(child["passed"] for child in children)}
        name = descriptor["node"]
        if name in comparisons:
            return comparisons[name]
        shape = tuple(descriptor["shape"])
        if descriptor["dtype"] == "int64":
            values = []
            for i in range(int(np.prod(shape))):
                low = memory.read_data(descriptor["address"] + 8 * i) & 0xFFFFFFFF
                high = memory.read_data(descriptor["address"] + 8 * i + 4) & 0xFFFFFFFF
                raw = low | (high << 32)
                values.append(raw if raw < (1 << 63) else raw - (1 << 64))
            result = np.asarray(values, dtype=np.int64).reshape(shape)
        elif descriptor["dtype"] == "float32":
            values = [struct.unpack("<f", struct.pack("<I", memory.read_data(descriptor["address"] + 4 * i) & 0xFFFFFFFF))[0]
                      for i in range(int(np.prod(shape)))]
            result = np.asarray(values, dtype=np.float32).reshape(shape)
        else:
            result = _read_bf16(memory, descriptor["address"], int(np.prod(shape))).reshape(shape)
        reference = references[name]
        arrays[f"result_{name}"] = result
        arrays[f"reference_{name}"] = reference
        try:
            metrics = _layer_compare_metrics(reference, result)
            passed = ((shape == () or metrics["cos_sim"] >= thresholds["cos_min"])
                      and metrics["rel_l2_error"] <= thresholds["rel_l2_max"]
                      and metrics["rel_max_abs_error"] <= thresholds["relmax_max"])
            if descriptor["dtype"] == "int64":
                passed = np.array_equal(result, reference)
            comparison = {"passed": passed, **metrics}
        except ValueError as error:
            comparison = {"passed": False, "error": str(error)}
        comparisons[name] = comparison
        return comparison

    if verbose:
        print("\n--- Schedule verification vs traced BF16 PyTorch graph ---")
    for kernel in schedule.manifest["kernels"]:
        metrics = compare(kernel["output"])
        if verbose:
            if "cos_sim" not in metrics and "error" not in metrics:
                print(f"  {kernel['node']} ({kernel['operation']}): "
                      f"{'PASS' if metrics['passed'] else 'OVER'} (tuple results)")
            elif "error" in metrics:
                print(f"  {kernel['node']}: FAIL ({metrics['error']})")
            else:
                print(f"  {kernel['node']} ({kernel['operation']}): "
                      f"{'PASS' if metrics['passed'] else 'OVER'} "
                      f"cos={metrics['cos_sim']:.6f}, "
                      f"max_abs={metrics['max_abs_error']:.6g}, "
                      f"rmse={metrics['rmse']:.6g}, "
                      f"rel_l2={metrics['rel_l2_error']:.6g}, "
                      f"relmax={metrics['rel_max_abs_error']:.6g}")

    output_names = []

    def compare_outputs(value):
        if isinstance(value, dict):
            if "node" in value and "address" in value:
                metrics = compare(value)
                if value["node"] not in output_names:
                    output_names.append(value["node"])
                if verbose:
                    print(f"  Graph output {value['node']}, shape={tuple(value['shape'])}: "
                          f"{'PASS' if metrics['passed'] else 'FAIL'}")
            else:
                for child in value.values():
                    compare_outputs(child)
        elif isinstance(value, list):
            for child in value:
                compare_outputs(child)

    compare_outputs(schedule.manifest["outputs"])
    def over(name):
        """Which strict thresholds a comparison misses, with the measured numbers."""
        m = comparisons[name]
        if "error" in m:
            return m["error"]
        if "cos_sim" not in m:
            return "exact comparison failed"
        parts = []
        if m["cos_sim"] < thresholds["cos_min"]:
            parts.append(f"cos={m['cos_sim']:.6f} < {thresholds['cos_min']}")
        if m["rel_l2_error"] > thresholds["rel_l2_max"]:
            parts.append(f"rel_l2={m['rel_l2_error']:.6g} > {thresholds['rel_l2_max']}")
        if m["rel_max_abs_error"] > thresholds["relmax_max"]:
            parts.append(f"relmax={m['rel_max_abs_error']:.6g} > {thresholds['relmax_max']}")
        return ", ".join(parts) or "exact (int64) comparison failed"

    verdict = schedule_gate(comparisons, output_names, strict_intermediates)
    all_passed, outputs_passed = verdict["passed"], verdict["outputs_passed"]
    gate, gate_passed = verdict["gate"], verdict["gate_passed"]
    output_failures = verdict["output_failures"]
    intermediate_failures = verdict["intermediate_failures"]
    # The whole-model image is held to the same packet rules as the per-layer ones.
    packet_legality = _pl.merge_legality(
        [emission.packet_legality], emission.packetizer or _pl.packetizer_choice(),
        checker=_pl.checker_info())
    packet_failures = _pl.legality_fail_reasons(packet_legality)
    for line in _format_packet_legality(packet_legality):
        print("  " + line, flush=True)
    verdict = {**verdict, "accuracy_gate_passed": gate_passed,
               "gate_passed": gate_passed and not packet_failures,
               "packet_legality_failures": packet_failures}
    gate_passed = verdict["gate_passed"]
    report = {**verdict,
              "packet_legality": packet_legality,
              "output_nodes": output_names,
              "over_threshold": {n: over(n) for n in output_failures + intermediate_failures},
              "thresholds": thresholds, "comparisons": comparisons,
              "coverage": coverage if coverage is not None else schedule_coverage(gm, schedule),
              "outputs": schedule.manifest["outputs"], "simulation_seconds": simulation_seconds}
    (Path(out_dir) / "schedule_verify.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez(Path(out_dir) / "schedule_outputs.npz", **arrays)
    if verbose or not gate_passed or intermediate_failures:
        limits = "cos>=0.999, rel_l2<=0.02, relmax<=0.05"
        print(f"  Graph outputs ({len(output_names)}): {'PASS' if outputs_passed else 'FAIL'} ({limits})")
        for name in output_failures:
            print(f"    FAIL {name}: {over(name)}")
        print(f"  All nodes strict ({len(comparisons)} comparisons): "
              f"{'PASS' if all_passed else 'FAIL'} ({limits})")
        for name in intermediate_failures:
            print(f"    {'FAIL' if strict_intermediates else 'WARNING'} intermediate {name}: {over(name)}")
        if intermediate_failures and not strict_intermediates:
            print("    Intermediates over the threshold do not fail the run by default; "
                  "--strict-intermediates makes them fatal.")
        for reason in packet_failures:
            print(f"    FAIL {reason}")
        print(f"  Overall: {'PASS' if gate_passed else 'FAIL'} (gate: {gate}; {limits}; "
              f"{_pl.gate_label(packet_legality)})")
        print(f"  Metrics: {out_dir}/schedule_verify.json; tensors: {out_dir}/schedule_outputs.npz")
    return report


# ── Validate mode ────────────────────────────────────────────────────────────

def end_to_end_verdict(
    comparisons: Dict[str, Dict],
    end_to_end: Optional[Dict],
    validate_inputs: str,
    strict_enforced: bool,
    strict_min_cos: float = 0.999,
    strict_max_rel_l2: float = 0.02,
    strict_max_relmax: float = 0.05,
    packet_legality: Optional[Dict] = None,
):
    """Return ``(verdict, strict_pass, strict_fail_reasons)`` for a validate run.

    *packet_legality* is the run's legality block (``codegen/packet_legality.py``).
    On a legal packetizer (the default) a violating or unaudited packet row is a
    strict failure like an accuracy miss: the numbers may be right on the
    functional simulator, but the RTL would drop part of such a packet.  With the
    explicit ``ATALLA_PACKETIZER=legacy`` opt-in it adds no reason (the run is
    stamped ``rtl_legal: false`` instead).

    Strict thresholds are always *evaluated* for chained runs, so ``strict_pass``
    is a measurement (``None`` only in oracle mode, where it does not apply).
    *strict_enforced* decides what a strict miss means:

    * ``"pass"``          strict thresholds met.
    * ``"fail"``          strict enforced and missed; or not enforced and output
                          cos <= ``RELAXED_MIN_COS``. ``run_graph.py`` exits 1.
    * ``"relaxed_pass"``  strict not enforced (``--relaxed-end`` / oracle), strict
                          missed or not applicable, output cos > ``RELAXED_MIN_COS``.
    * ``None``            not enforced and there is no output to compare.
    """
    reasons = []
    if validate_inputs == "chained":
        if end_to_end is None:
            reasons.append("missing reference or emulator output for strict check")
        for label, metrics in comparisons.items():
            # Scalar-loss cosine says little; check its magnitude errors instead.
            # ``not (x >= thr)`` so NaN metrics fail instead of slipping through.
            if label != "Loss" and not (metrics["cos_sim"] >= strict_min_cos):
                reasons.append(f"{label}: cos {metrics['cos_sim']:.6f} < {strict_min_cos}")
            if not (metrics["rel_l2_error"] <= strict_max_rel_l2):
                reasons.append(f"{label}: rel_l2 {metrics['rel_l2_error']:.6f} > {strict_max_rel_l2}")
            if not (metrics["rel_max_abs_error"] <= strict_max_relmax):
                reasons.append(f"{label}: relmax {metrics['rel_max_abs_error']:.6f} > {strict_max_relmax}")
        reasons.extend(_pl.legality_fail_reasons(packet_legality))
    strict_pass = (not reasons) if validate_inputs == "chained" else None
    relaxed_ok = end_to_end is not None and bool(end_to_end["cos_sim"] > RELAXED_MIN_COS)
    if strict_pass:
        verdict = "pass"
    elif strict_enforced:
        verdict = "fail"
    elif relaxed_ok:
        verdict = "relaxed_pass"
    elif end_to_end is None:
        verdict = None
    else:
        verdict = "fail"
    return verdict, strict_pass, reasons


def _format_packet_legality(b: Dict) -> list:
    """Lines printed on every run (also --quiet), next to the coverage lines."""
    if not b.get("images"):
        return [f"Packets: packetizer={b['packetizer']}; no emulated image to audit"]
    head = (f"Packets: packetizer={b['packetizer']}; {b['rows_checked']} rows in "
            f"{b['images_checked']}/{b['images']} images audited, "
            f"{b['violating_rows']} violate the RTL packet rules")
    if b["rtl_legal"]:
        return [head + " -> RTL-legal"]
    lines = [head + " -> NOT RTL-legal"]
    if b["packetizer"] not in _pl.LEGAL_PACKETIZERS:
        lines.append(f"  ({_pl.PACKETIZER_ENV}={b['packetizer']} is an explicit opt-in to a packetizer "
                     "the RTL does not accept; packet counts from this run are not hardware numbers)")
    for rule, n in (b.get("per_rule") or {}).items():
        lines.append(f"  {rule}: {n} rows")
    for e in (b.get("examples") or [])[:2]:
        lines.append(f"  e.g. {e}")
    return lines


_NOT_ON_SIM = ("numpy", "skip", "passthrough_ref")


def _validate_coverage(stats: Dict, nodes: list, strict: bool) -> Dict:
    """Summarize where each operator node of a validate run executed."""
    by_backend: Dict[str, Counter] = {}
    for entry in nodes:
        by_backend.setdefault(entry["backend"], Counter())[entry["op"]] += 1
    operators = len(nodes)
    not_on_sim = [e for e in nodes if e["backend"] in _NOT_ON_SIM]
    return {
        "mode": "validate",
        "operators": operators,
        "emulated": stats["emulated"],
        "numpy": stats["numpy"],
        "skip": stats["skip"],
        "passthrough": stats["passthrough"],
        "passthrough_layout": stats["passthrough_layout"],
        "passthrough_ref": stats["passthrough_ref"],
        "ops_by_backend": {k: dict(v) for k, v in by_backend.items()},
        "not_on_simulator": [{k: e[k] for k in ("node", "op", "backend", "detail") if k in e}
                             for e in not_on_sim],
        "strict_requested": bool(strict),
        "strict_pass": (not not_on_sim) if strict else None,
        "nodes": nodes,
    }


def _format_validate_coverage(c: Dict) -> list:
    def ops(backend):
        items = c["ops_by_backend"].get(backend, {})
        return ", ".join(f"{op} x{n}" for op, n in sorted(items.items())) or "none"

    lines = [
        f"COVERAGE (validate): {c['operators']} operators = {c['emulated']} emulated on the simulator, "
        f"{c['numpy']} host NumPy, {c['skip']} skipped, {c['passthrough']} passthrough "
        f"({c['passthrough_layout']} layout-only, {c['passthrough_ref']} PyTorch reference / not executed)",
    ]
    if c["passthrough_layout"]:
        lines.append("  layout-only passthrough (host reshape/alias/cast of the chained value): "
                     f"{ops('passthrough_layout')}")
    if c["numpy"]:
        lines.append(f"  host NumPy: {ops('numpy')}")
    if c["skip"]:
        lines.append(f"  skipped: {ops('skip')}")
    if c["passthrough_ref"]:
        lines.append(f"  NOT EXECUTED ON ATALLA (reference passthrough): {ops('passthrough_ref')}")
    if c["strict_requested"]:
        if c["strict_pass"]:
            lines.append("  --strict-coverage: PASS (every compute operator ran on the simulator)")
        else:
            names = ", ".join(f"{e['node']} [{e['op']}: {e['backend']}]" for e in c["not_on_simulator"])
            lines.append(f"  --strict-coverage: FAIL ({len(c['not_on_simulator'])} operators not on the "
                         f"simulator: {names})")
    return lines


def run_validate(
    gm,
    model: nn.Module,
    example_input: torch.Tensor,
    out_dir: str,
    verbose: bool = True,
    *,
    training: bool = False,
    expected_output: Optional[torch.Tensor] = None,
    all_gradient_losses: bool = False,
    kernel_bundle_dir: Optional[str] = None,
    kernel_bundle_ops: Optional[FrozenSet[str]] = None,
    metrics_json_path: Optional[str] = None,
    layer_metrics_csv_path: Optional[str] = None,
    validate_inputs: str = "chained",
    strict_end_to_end: bool = False,
    strict_min_cos: float = 0.999,
    strict_max_rel_l2: float = 0.02,
    strict_max_relmax: float = 0.05,
    progress: Optional[ProgressWriter] = None,
    model_name: Optional[str] = None,
    strict_coverage: bool = False,
    model_size: Optional[Dict] = None,
) -> Dict:
    """Per-node compile → emulate → compare vs PyTorch golden.

    ``progress`` (a :class:`ProgressWriter`) streams start / node_start / node_done / done
    events (API_CONTRACT.md A). Per-node backend choices, including ``--overrides``
    (contract B), come from ``graph.overrides.resolve_backend`` via :func:`graph_decisions`;
    ``gm.meta['plan_overrides']`` is set by :func:`build_graph`.

    ``expected_output`` supplies the ``target`` placeholder for backward graphs;
    its dtype is preserved. The model input is converted to BF16 as before.
    ``all_gradient_losses`` prints every gradient's metrics instead of only the worst.

    ``validate_inputs``:
      * ``chained`` — each layer consumes the previous layer's emulator output
        (end-to-end integration). Per-layer cos mixes accumulated drift with the
        local kernel error; the meaningful end-to-end signal is the final output
        metrics. With ``ATALLA_KERNEL_SOURCE=runtime`` bookkeeping operations run
        on actual cached values on the host and nodes without a kernel or explicit
        host implementation raise an error; by default such nodes are recorded as
        passthrough and reported in the coverage block (see ``strict_coverage``).
      * ``oracle`` — before each emulated op, ``_apply_oracle_inputs`` copies
        every tensor from ``ref_activations`` into the cache so that kernel
        inputs match PyTorch. Per-layer output is still compared to ref for that
        node; **final output cos can be perfect while matmul (etc.) layers still
        show bad cos/rmse**, because later ops are fed ref activations again, not
        the bad emulator outputs. Unsupported nodes may also use reference
        fallback in this mode, reported separately in the statistics
        (``reference_fallback`` with the runtime kernels, ``passthrough_ref`` otherwise).

    If ``kernel_bundle_dir`` is set, the first emulated node for each op in
    ``kernel_bundle_ops`` (default: conv, relu, maxpool, matmul, add) copies
    ``.c`` / ``.s`` / ``.in``, and ``verify.json`` (metrics)
    into a subdirectory.

    For *validate_inputs* = *chained* the result always carries *strict_pass* and
    *strict_fail_reasons* (prediction, loss, or a gradient violating
    *strict_min_cos* / *strict_max_rel_l2* / *strict_max_relmax*; a meaningful E2E
    error bar, not direction-only cos). *strict_end_to_end* only decides whether a
    strict miss makes ``result["verdict"]`` ``"fail"`` or ``"relaxed_pass"`` (see
    ``end_to_end_verdict``). The CLI enforces strict by default (``--relaxed-end``
    opts out); this function's default stays ``False`` for library callers.

    Coverage is always printed (also with ``verbose=False``) and returned in
    ``out["coverage"]``: how many operator nodes ran on the simulator, on host NumPy,
    were skipped, or were passed through. Passthrough is split into *layout* (host
    reshape/transpose of the chained simulator value, no arithmetic) and *ref* (the
    PyTorch reference activation is copied in, which also resets accumulated error).
    With *strict_coverage*, ``out["coverage"]["strict_pass"]`` is false when any
    operator is NumPy, skipped, or reference passthrough.

    If *strict_end_to_end* is true and *validate_inputs* is *chained*, the
    result includes *strict_fail_reasons* when the prediction, loss, or a gradient violates
    *strict_min_cos* / *strict_max_rel_l2* / *strict_max_relmax* (defaults for
    a meaningful E2E error bar, not direction-only cos).
    """
    if validate_inputs not in ("chained", "oracle"):
        raise ValueError("validate_inputs must be 'chained' or 'oracle'")
    if training or gm.meta.get("include_backward"):
        if expected_output is None:
            raise ValueError("Backward validation requires expected_output for target")
        placeholder_inputs = {
            "x": example_input.bfloat16(),
            "target": expected_output,
        }
    else:
        placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
        if len(placeholders) != 1:
            raise ValueError("Forward validation requires exactly one input placeholder")
        placeholder_inputs = {placeholders[0].target: example_input.bfloat16()}
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    bundle_ops = kernel_bundle_ops or DEFAULT_KERNEL_BUNDLE_OPS
    bundle_exported: Optional[Set[str]] = set() if kernel_bundle_dir else None

    if (training):
        ref_activations = extract_input_data(gm, example_input.bfloat16(), expected_output)
    else:
        ref_activations = extract_input_data(gm, example_input.bfloat16())

    activation_cache: Dict[str, np.ndarray] = {}

    # ``host`` / ``reference_fallback`` are counted by the strict forward contract
    # (ATALLA_KERNEL_SOURCE=runtime, see ``strict_contract`` below); they stay 0 otherwise.
    stats = {"total": 0, "emulated": 0, "numpy": 0, "passthrough": 0, "skip": 0,
             "passthrough_layout": 0, "passthrough_ref": 0,
             "host": 0, "reference_fallback": 0}
    # atalla-linalg-kernels validation contract: chained validation never substitutes a
    # PyTorch reference value. alias / dtype copy / ones_like run on the host from the
    # actual cached values, and a node with no kernel and no host implementation raises
    # (oracle mode may fall back to the reference, counted as ``reference_fallback``).
    # The default (close/fa26-final) records such nodes as passthrough and reports them
    # in the coverage block; --strict-coverage turns that into a failure.
    strict_contract = _runtime_kernels()
    coverage_nodes: list = []

    def _cover(node, backend: str, detail: Optional[str] = None) -> None:
        coverage_nodes.append({
            "node": node.name,
            "op": str(node.meta.get("atalla_op") or getattr(node.target, "__name__", node.target)),
            "backend": backend,
            **({"detail": detail} if detail else {}),
        })
    kernel_metrics = []
    legality_records = []  # one per emulated image (None = not audited)
    progress = progress or ProgressWriter(None)
    overrides: Optional[PlanOverrides] = gm.meta.get("plan_overrides")
    decisions = graph_decisions(gm, overrides)
    all_nodes = list(gm.graph.nodes)
    progress.emit("start", model=model_name, mode="validate", total_nodes=len(all_nodes),
                  compute_nodes=_count_compute(decisions))

    if verbose:
        print(f"\n--- Graph (validate_inputs={validate_inputs}) ---")
        print(
            "  Note: cos similarity is direction-only (ignores scale). Prefer "
            "rmse, rel_l2, rel_max_abs (max_abs / max|ref|) for element error. "
            "Refs use the traced BF16 model (numpy float), i.e. BF16 matmul semantics."
        )
        if validate_inputs == "chained":
            print(
                "  chained: true pipeline — bad early layers corrupt later "
                "per-layer cos."
            )
        else:
            print(
                "  oracle: ref activations reloaded before each emulated op — "
                "good final output does NOT imply every kernel matched ref."
            )
        for node in gm.graph.nodes:
            op = node.meta.get("atalla_op", "?")
            shape = get_node_shape(node)
            kt = node.meta.get("kernel_type", "-")
            print(f"  {node.name:30s}  {str(op):15s}  {str(kt):12s}  {shape}")
        print()

    for index, node in enumerate(all_nodes):
        atalla_op = node.meta.get("atalla_op")

        if node.op == "output":
            continue

        stats["total"] += 1
        dec = decisions[node.name]
        ev = _node_event_fields(index, node, dec)
        t_node = time.time()
        progress.current_node = node.name
        progress.emit("node_start", **ev)

        def _node_done(km: Optional[Dict] = None, backend: Optional[str] = None) -> None:
            fields = dict(ev)
            if backend is not None:
                fields["backend"] = backend
            progress.emit("node_done", **fields, **_km_to_progress(km),
                          elapsed_s=time.time() - t_node)

        if node.op == "placeholder":
            value = placeholder_inputs[node.target].detach().cpu()
            if value.dtype == torch.bfloat16:
                value = value.float()  # NumPy cannot represent BF16 directly.
            activation_cache[node.name] = value.numpy().copy()
            if verbose:
                print(f"  [{node.name}] placeholder")
            _node_done()
            continue

        if node.op == "get_attr":
            attr = gm
            for part in node.target.split("."):
                attr = getattr(attr, part)
            activation_cache[node.name] = (
                attr.detach().bfloat16().float().cpu().numpy()
                if isinstance(attr, torch.Tensor) else np.array(attr)
            )
            if verbose:
                print(f"  [{node.name}] get_attr")
            _node_done()
            continue

        if strict_contract and node.op == "call_function" and node.target in (
            torch.ops.aten.alias.default, torch.ops.aten._to_copy.default,
            torch.ops.aten.ones_like.default,
        ):
            activation_cache[node.name] = _execute_host_tensor_op(node, activation_cache)
            stats["host"] += 1
            _cover(node, "passthrough_layout", "host alias/cast/constant of the chained value")
            if verbose:
                print(f"  [{node.name}] {atalla_op} -> host (actual inputs)")
            _node_done(backend="passthrough")
            continue

        # Shape operations use cached execution values, not reference activations.
        # Default contract only: an unmapped op (atalla_op None) with a cached input is
        # forwarded unchanged and reported as reference passthrough; the strict contract
        # sends it to emit_node, which raises below.
        if atalla_op in (("flatten", "dropout", "transpose") if strict_contract
                         else ("flatten", "dropout", "transpose", None)):
            if node.args and isinstance(node.args[0], torch.fx.Node):
                prev = node.args[0]
                if prev.name in activation_cache:
                    data = activation_cache[prev.name]
                    out_shape = get_node_shape(node)
                    if atalla_op == "transpose" and len(node.args) >= 3:
                        dims = [a if not isinstance(a, torch.fx.Node) else 0
                                for a in node.args[1:]]
                        try:
                            data = np.transpose(data, _resolve_transpose(data.ndim, dims))
                        except Exception:
                            data = data.T
                    elif out_shape:
                        try:
                            data = data.reshape(out_shape)
                        except ValueError:
                            data = data.flatten()
                    activation_cache[node.name] = data
                    stats["passthrough"] += 1
                    if atalla_op in ("flatten", "dropout", "transpose"):
                        # Host reshape/transpose (or eval-mode dropout identity) of the
                        # chained value: no arithmetic, no reference data.
                        stats["passthrough_layout"] += 1
                        _cover(node, "passthrough_layout", "host layout of the chained value")
                    else:
                        # Unknown op: the first input is forwarded (reshaped) unchanged, so
                        # whatever this op computes is NOT applied. Counted with reference
                        # passthrough because the op itself did not run anywhere.
                        stats["passthrough_ref"] += 1
                        _cover(node, "passthrough_ref",
                               "unmapped op: first input forwarded unchanged (op not executed)")
                    if verbose:
                        print(f"  [{node.name}] {atalla_op or 'passthrough'} -> {data.shape}")
                    _node_done(backend="passthrough")
                    continue

            if not strict_contract and node.name in ref_activations:
                activation_cache[node.name] = ref_activations[node.name]
                stats["passthrough"] += 1
                stats["passthrough_ref"] += 1
                _cover(node, "passthrough_ref", "PyTorch reference activation copied in")
                if verbose:
                    print(f"  [{node.name}] passthrough (ref)")
                _node_done(backend="passthrough")
                continue

        # ── Overrides (contract B): skip -> identity, numpy -> chained reference ──
        if dec.error and dec.backend != "emulator":
            progress.emit("error", message=dec.error, node=node.name, fatal=False)
            if verbose:
                print(f"  [{node.name}] override warning: {dec.error}")

        if dec.backend == "skip":
            src = dec.skip_source
            if src in activation_cache:
                r = np.asarray(activation_cache[src], dtype=np.float32)
            else:
                r = np.asarray(ref_activations[node.name], dtype=np.float32)
            out_shape = get_node_shape(node)
            if out_shape and r.size == int(np.prod(out_shape)):
                r = r.reshape(out_shape)
            activation_cache[node.name] = r
            stats["skip"] += 1
            _cover(node, "skip", f"override: identity on {src}")
            km = {"name": node.name, "op": atalla_op, "backend": "skip",
                  "shape": list(r.shape), "elems": int(r.size), "skip_source": src}
            ref = ref_activations.get(node.name)
            if ref is not None and np.asarray(ref).shape == r.shape:
                km.update(_layer_compare_metrics(ref, r))
            kernel_metrics.append(km)
            if verbose:
                print(f"  [{node.name}] {atalla_op} -> SKIP (identity on {src}) {r.shape}")
            _node_done(km, backend="skip")
            continue

        if dec.backend == "numpy" and dec.forced:
            r = _eval_node_reference(node, gm, activation_cache, ref_activations)
            activation_cache[node.name] = r
            stats["numpy"] += 1
            _cover(node, "numpy", "override: forced host NumPy")
            km = {"name": node.name, "op": atalla_op, "backend": "numpy",
                  "shape": list(r.shape), "elems": int(r.size), "forced": True,
                  "reason": dec.reason}
            ref = ref_activations.get(node.name)
            if ref is not None and np.asarray(ref).shape == r.shape:
                km.update(_layer_compare_metrics(ref, r))
            kernel_metrics.append(km)
            if verbose:
                extra = f" (cos={km['cos_sim']:.6f})" if "cos_sim" in km else ""
                print(f"  [{node.name}] {atalla_op} -> NumPy (forced) {r.shape}{extra}")
            _node_done(km, backend="numpy")
            continue

        if validate_inputs == "oracle" and atalla_op in _EMU_ATALLA_OPS:
            _apply_oracle_inputs(activation_cache, ref_activations)

        emission = emit_node(node, gm, activation_cache)

        if emission is None:
            if strict_contract:
                if validate_inputs == "chained" or node.name not in ref_activations:
                    raise NotImplementedError(
                        f"Unsupported node {node.name} ({node.target}): no kernel or "
                        "host implementation; chained validation cannot use reference values"
                    )
                activation_cache[node.name] = ref_activations[node.name].copy()
                stats["reference_fallback"] += 1
                if verbose:
                    print(f"  [{node.name}] {atalla_op} -> reference fallback (oracle only)")
                _cover(node, "passthrough_ref", "no emitter: PyTorch reference activation copied in (oracle only)")
                _node_done(backend="passthrough")
                continue
            chained = _eval_alias_like(node, activation_cache)
            if chained is not None:
                # alias / clone / dtype cast / ones_like: no arithmetic. Derive the value
                # from the chained simulator result instead of copying the PyTorch
                # reference, which would silently reset the accumulated error.
                activation_cache[node.name] = chained
                stats["passthrough"] += 1
                stats["passthrough_layout"] += 1
                _cover(node, "passthrough_layout", "host alias/cast/constant of the chained value")
                if verbose:
                    print(f"  [{node.name}] {atalla_op} -> passthrough (chained alias/cast)")
                _node_done(backend="passthrough")
                continue
            if node.name in ref_activations:
                activation_cache[node.name] = ref_activations[node.name]
                detail = "no emitter: PyTorch reference activation copied in"
            else:
                detail = "no emitter: first input forwarded unchanged (op not executed)"
                if node.args and isinstance(node.args[0], torch.fx.Node):
                    prev_name = node.args[0].name
                    if prev_name in activation_cache:
                        activation_cache[node.name] = activation_cache[prev_name]
            stats["passthrough"] += 1
            stats["passthrough_ref"] += 1
            _cover(node, "passthrough_ref", detail)
            if verbose:
                print(f"  [{node.name}] {atalla_op} -> passthrough")
            _node_done(backend="passthrough")
            continue

        if emission.skip_emulator:
            if dec.backend == "emulator" and dec.forced:
                msg = (f"emulator requested for {node.name} ({atalla_op}) but the emitter has no "
                       f"kernel image for this configuration; fell back to NumPy")
                progress.emit("error", message=msg, node=node.name, fatal=False)
                if verbose:
                    print(f"  [{node.name}] override warning: {msg}")
            activation_cache[node.name] = emission.numpy_result
            stats["numpy"] += 1
            _cover(node, "numpy", "emitter chose host NumPy for this configuration")
            r = emission.numpy_result
            km = {"name": node.name, "op": atalla_op, "backend": "numpy",
                  "shape": list(r.shape), "elems": int(r.size), "reason": dec.reason}
            ref = ref_activations.get(node.name)
            if ref is not None:
                km.update(_layer_compare_metrics(ref, r))
            kernel_metrics.append(km)
            if verbose:
                extra = ""
                if "cos_sim" in km:
                    extra = (
                        f" (cos={km['cos_sim']:.6f}, rmse={km['rmse']:.6f}, "
                        f"rel_l2={km['rel_l2_error']:.6f}, "
                        f"relmax={km['rel_max_abs_error']:.6f})"
                    )
                print(f"  [{node.name}] {atalla_op} -> NumPy {r.shape}{extra}")
            _node_done(km, backend="numpy")
            continue

        # Compile + emulate
        _t_compile, _c_compile = time.time(), _cpu_seconds()
        compile_and_assemble(emission, out_dir, node.name)
        in_file = f"{out_dir}/{node.name}.in"
        Path(in_file).write_text(render_in_file(emission))
        _compile_s, _compile_cpu = time.time() - _t_compile, _cpu_seconds() - _c_compile

        if verbose:
            print(f"  [{node.name}] {atalla_op} -> emulator "
                  f"(0x{emission.output_addr:X}, {emission.output_elements} elems)...",
                  end=" ", flush=True)

        _t_sim, _c_sim = time.time(), _cpu_seconds()
        mem, eu = _run_emulator(in_file, out_dir, node.name)
        _sim_s, _sim_cpu = time.time() - _t_sim, _cpu_seconds() - _c_sim
        result = _read_bf16(mem, emission.output_addr, emission.output_elements)
        if getattr(emission, "pad_crop", None) is not None:
            # GEMM C is stored on a padded (Mp, Np) tile grid; keep the logical (M, N).
            result = crop_padded_result(result, emission.pad_crop)

        if emission.output_shape is not None:
            try:
                result = result.reshape(emission.output_shape)
            except ValueError:
                pass

        if emission.softmax_post is not None:
            sp = emission.softmax_post
            result = result.reshape(sp["packed_shape"]).transpose(sp["inverse_axes"])

        if emission.conv_post is not None:
            cp = emission.conv_post
            raw = result.reshape(cp["Ho"], cp["Wo"], cp["C"])
            result = raw.transpose(2, 0, 1).reshape(cp["final_shape"])

        # Generated tiled maxpool only (kernels/maxpool.py): the kernel reduces each
        # window vertically, the horizontal reduction is done here. The runtime
        # pooling kernel (pooling_nchw_max.c) reduces the whole window and sets no
        # maxpool_post.
        if emission.maxpool_post is not None:
            pp = emission.maxpool_post
            raw = result.reshape(pp["C"], pp["H_out"], pp["W"])
            out = np.empty((pp["C"], pp["H_out"], pp["W_out"]), dtype=np.float32)
            for c in range(pp["C"]):
                for oh in range(pp["H_out"]):
                    for ow in range(pp["W_out"]):
                        base = ow * pp["stride"]
                        out[c, oh, ow] = max(
                            float(raw[c, oh, base + p])
                            for p in range(pp["pool"])
                            if base + p < pp["W"]
                        )
            result = out.reshape(pp["final_shape"])

        activation_cache[node.name] = result
        stats["emulated"] += 1
        _cover(node, "emulator")

        eu.perf_metrics.update_derived_metrics()
        pm = eu.perf_metrics.metrics
        ref = ref_activations.get(node.name)
        pk = int(pm.get("packets_executed", pm.get("packets", 0)))
        ins = int(pm.get("instructions_executed", pm.get("instructions", 0)))
        km = {
            "name": node.name,
            "op": atalla_op,
            "backend": "emulator",
            "shape": list(result.shape),
            "elems": int(result.size),
            "packets": pk,
            "instructions": ins,
            "packets_executed": pk,
            "instructions_executed": ins,
            # Packets with at least one instruction: what a pipeline issues. The
            # difference to packets_executed is all-NOP latency-stall rows.
            "packets_executed_non_nop": int(pm.get("packets_executed_non_nop", pk)),
            "sched_packets": int(emission.sched_packets),
            "sched_slots_filled": int(emission.sched_slots_filled),
            "sched_slot_efficiency": float(emission.sched_slot_efficiency),
            "sched_slot_histogram": dict(emission.sched_slot_histogram),
            "bytes_loaded": int(pm.get("bytes_loaded", 0)),
            "bytes_loaded_sp0": int(pm.get("bytes_loaded_sp0", 0)),
            "bytes_loaded_sp1": int(pm.get("bytes_loaded_sp1", 0)),
            "bytes_written": int(pm.get("bytes_written", 0)),
            "bytes_stored_sp0": int(pm.get("bytes_stored_sp0", 0)),
            "bytes_stored_sp1": int(pm.get("bytes_stored_sp1", 0)),
            "flops_total": float(pm.get("flops_total", 0.0)),
            "flops_matmul": float(pm.get("flops_matmul", 0.0)),
            "flops_vector": float(pm.get("flops_vector", 0.0)),
            "flops_scalar": float(pm.get("flops_scalar", 0.0)),
            "moveconvert_ops": int(pm.get("moveconvert_ops", 0)),
            **{
                f"dyn_retired_{b}": int(pm.get(f"dyn_retired_{b}", 0))
                for b in RETIRED_BUCKET_NAMES
            },
            "arithmetic_intensity": float(pm.get("arithmetic_intensity", 0.0)),
            "arithmetic_intensity_loads": float(pm.get("arithmetic_intensity_loads", 0.0)),
            "kernel_variant": dec.variant,
            "reason": dec.reason,
            # Host time in seconds for AtallaC -> asm -> packets -> .in text
            # ("compile") and for the functional-simulator run (image load +
            # execute + state dumps). *_s is wall time, *_cpu_s is user+system CPU
            # of this process and its children (independent of host load).
            "host_compile_s": round(_compile_s, 3),
            "host_sim_s": round(_sim_s, 3),
            "host_compile_cpu_s": round(_compile_cpu, 3),
            "host_sim_cpu_s": round(_sim_cpu, 3),
            "packetizer": emission.packetizer,
            "packet_rows_checked": (emission.packet_legality or {}).get("rows_checked"),
            "packet_violating_rows": (emission.packet_legality or {}).get("violating_rows"),
            "packet_rule_counts": (emission.packet_legality or {}).get("per_rule"),
        }
        legality_records.append(emission.packet_legality)
        km.update(emission.layer_metrics)
        if ref is not None:
            cmpm = _layer_compare_metrics(ref, result)
            km.update(cmpm)
            km["max_diff"] = cmpm["max_abs_error"]
            km["emu_norm"] = float(np.linalg.norm(result.flatten()))
            km["ref_norm"] = float(np.linalg.norm(ref.flatten()))
            km["emu_nz"] = _nz_count(result)
            km["ref_nz"] = _nz_count(ref)
        kernel_metrics.append(km)

        if (
            bundle_exported is not None
            and atalla_op in bundle_ops
            and atalla_op not in bundle_exported
        ):
            bundle_exported.add(atalla_op)
            bdir = Path(kernel_bundle_dir) / f"{atalla_op}_{node.name}"
            bdir.mkdir(parents=True, exist_ok=True)
            tag = node.name
            for ext in (".c", ".s", ".in"):
                src = Path(out_dir) / f"{tag}{ext}"
                if src.is_file():
                    shutil.copy(src, bdir / src.name)
            (bdir / "verify.json").write_text(json.dumps(km, indent=2) + "\n")

        if verbose:
            cos = km.get("cos_sim")
            if isinstance(cos, float):
                extra = (
                    f", max_abs={km['max_abs_error']:.6f}, "
                    f"relmax={km['rel_max_abs_error']:.6f}, "
                    f"rmse={km['rmse']:.6f}, rel_l2={km['rel_l2_error']:.6f}, "
                    f"emu_norm={km['emu_norm']:.6f}, ref_norm={km['ref_norm']:.6f}, "
                    f"emu_nz={km['emu_nz']}, ref_nz={km['ref_nz']}"
                    if "max_abs_error" in km else ""
                )
                se = km.get("sched_slot_efficiency", 0.0)
                print(
                    f"done (cos={cos:.6f}{extra}, "
                    f"slot_eff={se:.3f}, bytes_ld={km['bytes_loaded']}, bytes_st={km['bytes_written']})"
                )
            else:
                print("done")
        _node_done(km, backend="emulator")

    progress.current_node = None

    # Final output comparison
    output_node = next((n for n in gm.graph.nodes if n.op == "output"), None)
    emu_out = None
    if output_node and output_node.args:
        out_arg = output_node.args[0]
        if isinstance(out_arg, torch.fx.Node) and out_arg.name in activation_cache:
            emu_out = activation_cache[out_arg.name]
        elif isinstance(out_arg, (tuple, list)):
            for a in out_arg:
                if isinstance(a, torch.fx.Node) and a.name in activation_cache:
                    emu_out = activation_cache[a.name]
                    break

    ref_out = ref_activations.get("output")
    elapsed = time.time() - t0

    coverage = _validate_coverage(stats, coverage_nodes, strict_coverage)
    if verbose:
        print(f"\n--- Results ({elapsed:.2f}s) ---")
        print(f"  Nodes: {stats['total']} total, {stats['emulated']} emulated, "
              f"{stats['numpy']} numpy, {stats['passthrough']} passthrough, "
              f"{stats['skip']} skipped, "
              f"{stats['host']} host, {stats['reference_fallback']} reference fallback")
    # Coverage is printed on every run, including --quiet: an accuracy number means
    # little without knowing how many operators actually ran on the simulator.
    for line in _format_validate_coverage(coverage):
        print("  " + line, flush=True)

    aggregate_metrics = _aggregate_kernel_metrics(kernel_metrics)
    used = {k.get("packetizer") for k in kernel_metrics if k.get("backend") == "emulator"}
    packet_legality = _pl.merge_legality(
        legality_records,
        used.pop() if len(used) == 1 else ("mixed" if used else _pl.packetizer_choice()),
        checker=_pl.checker_info() if legality_records else None)
    for line in _format_packet_legality(packet_legality):
        print("  " + line, flush=True)

    end_to_end: Optional[Dict] = None
    training_metrics = None
    comparisons = {}
    if emu_out is not None and ref_out is not None:
        end_cmp = _layer_compare_metrics(ref_out, emu_out)
        end_to_end = end_cmp
        comparisons["Output"] = end_cmp
        cos = end_cmp["cos_sim"]
        if verbose:
            print(f"  Output: emu={emu_out.shape} ref={ref_out.shape}")
            print(
                f"  cos={cos:.6f}  max_abs={end_cmp['max_abs_error']:.6f}  "
                f"relmax={end_cmp['rel_max_abs_error']:.6f}  "
                f"rmse={end_cmp['rmse']:.6f}  rel_l2={end_cmp['rel_l2_error']:.6f}"
            )

    if gm.meta.get("include_backward"):
        _, loss_node, gradient_nodes = output_node.args[0]
        ref_loss = ref_activations[loss_node.name]
        result_loss = activation_cache[loss_node.name]
        loss_metrics = _layer_compare_metrics(ref_loss, result_loss)
        gradients, worst = _compare_gradients(
            gradient_nodes, ref_activations, activation_cache
        )
        comparisons["Loss"] = loss_metrics
        comparisons.update({f"Gradient {name}": metrics
                            for name, metrics in gradients.items() if metrics is not None})
        training_metrics = {
            "loss": {"reference": float(np.asarray(ref_loss).item()),
                     "result": float(np.asarray(result_loss).item()), **loss_metrics},
            "gradients": gradients,
            "worst_gradient": worst,
        }
        if verbose:
            print(
                f"  Loss: result={training_metrics['loss']['result']:.8g} "
                f"ref={training_metrics['loss']['reference']:.8g}, "
                f"abs_error={loss_metrics['max_abs_error']:.6g}, "
                f"rmse={loss_metrics['rmse']:.6g}, rel_l2={loss_metrics['rel_l2_error']:.6g}, "
                f"relmax={loss_metrics['rel_max_abs_error']:.6g}"
            )
            unused = sum(metrics is None for metrics in gradients.values())
            print(f"  Gradients: {len(gradients) - unused} compared, {unused} unused")
            reported_gradients = {}
            if all_gradient_losses:
                reported_gradients = gradients
            elif worst is not None:
                reported_gradients = {worst["name"]: worst}
            for name, metrics in reported_gradients.items():
                if metrics is None:
                    print(f"  Gradient: {name}, unused")
                    continue
                label = "Gradient" if all_gradient_losses else "Worst gradient (lowest cosine)"
                print(
                    f"  {label}: {name}, "
                    f"cos={metrics['cos_sim']:.6f}, max_abs={metrics['max_abs_error']:.6g}, "
                    f"rmse={metrics['rmse']:.6g}, rel_l2={metrics['rel_l2_error']:.6g}, "
                    f"relmax={metrics['rel_max_abs_error']:.6g}"
                )

    strict_enforced = bool(strict_end_to_end) and validate_inputs == "chained"
    verdict, strict_pass, strict_fail_reasons = end_to_end_verdict(
        comparisons, end_to_end, validate_inputs, strict_enforced,
        strict_min_cos=strict_min_cos, strict_max_rel_l2=strict_max_rel_l2,
        strict_max_relmax=strict_max_relmax,
        packet_legality=packet_legality,
    )

    if verbose:
        if end_to_end is not None or strict_enforced:
            thr = (f"cos≥{strict_min_cos}, rel_l2≤{strict_max_rel_l2}, "
                   f"relmax≤{strict_max_relmax}, {_pl.gate_label(packet_legality)}")
            if verdict == "pass":
                print(f"  PASS (strict: {thr})")
            elif verdict == "fail" and strict_enforced:
                print(
                    "  FAIL (strict chained end-to-end: cos + rel_l2 + relmax + packet legality):\n  - "
                    + "\n  - ".join(strict_fail_reasons)
                )
                print("  (strict is the default; --relaxed-end downgrades this to a "
                      f"cos>{RELAXED_MIN_COS} check)")
            elif verdict == "relaxed_pass" and validate_inputs == "oracle":
                print(
                    f"  RELAXED PASS (cos>{RELAXED_MIN_COS}) — in oracle mode, prefer rel_l2/relmax; "
                    "per-layer can still be poor."
                )
            elif verdict == "relaxed_pass":
                print(
                    f"  RELAXED PASS (cos>{RELAXED_MIN_COS} only; --relaxed-end) — STRICT THRESHOLDS "
                    f"NOT MET ({thr}):\n  - " + "\n  - ".join(strict_fail_reasons)
                )
            elif verdict == "fail":
                print(
                    f"  FAIL (relaxed: output cos {end_to_end['cos_sim']:.6f} <= {RELAXED_MIN_COS})"
                    + ("".join("\n  - " + r for r in strict_fail_reasons))
                )
            if validate_inputs == "oracle":
                print(
                    "\n  Oracle caveat: inputs are reset from PyTorch before each "
                    "emulated op, so the last add can be exact even when matmul "
                    "outputs vs ref are poor."
                )

    if verbose:
        am = aggregate_metrics
        print("\n--- Aggregate metrics (all emulated layers) ---")
        print(f"  Static slot efficiency (all scheduled packets): {am['aggregate_static_slot_efficiency']:.4f}")
        print(f"  Static slot efficiency (non-empty packets only): {am['aggregate_static_slot_efficiency_nonempty']:.4f}")
        print(f"  Dynamic slot efficiency (emulator retired): {am['aggregate_dynamic_slot_efficiency']:.4f}")
        print(f"  Total bytes loaded / written: {am['total_bytes_loaded']} / {am['total_bytes_written']}")
        print(f"  Total FLOPs (model counters): {am['total_flops']:.0f}")
        print(f"  Aggregate arithmetic intensity (FLOPs / byte moved): {am['aggregate_arithmetic_intensity']:.4f}")

    out = {
        "stats": stats,
        "elapsed_s": elapsed,
        "validate_inputs": validate_inputs,
        "kernel_metrics": kernel_metrics,
        "aggregate_metrics": aggregate_metrics,
        "emulator_output": emu_out,
        "reference_output": ref_out,
        "activations": activation_cache,
        "coverage": coverage,
        "end_to_end": end_to_end,
        "training_metrics": training_metrics,
        "strict_end_to_end": strict_enforced,
        "strict_pass": strict_pass,
        "strict_fail_reasons": strict_fail_reasons,
        "verdict": verdict,
        "packet_legality": packet_legality,
    }
    if metrics_json_path:
        Path(metrics_json_path).parent.mkdir(parents=True, exist_ok=True)
        # JSON-serializable snapshot for posters / spreadsheets
        blob = {
            "model": getattr(model, "__class__", type(model)).__name__,
            # Size parameters the model was built with (CLI --scale/--tokens/--dim/...).
            "model_size": model_size,
            "validate_inputs": validate_inputs,
            "aggregate_metrics": aggregate_metrics,
            "kernel_metrics": kernel_metrics,
            "stats": stats,
            "coverage": coverage,
            "elapsed_s": elapsed,
            "host_time": {
                key: round(sum(float(k.get(key, 0.0)) for k in kernel_metrics), 3)
                for key in ("host_compile_s", "host_sim_s", "host_compile_cpu_s", "host_sim_cpu_s")
            },
            "end_to_end": end_to_end,
            "training_metrics": training_metrics,
            "strict_pass": out["strict_pass"],
            "strict_fail_reasons": strict_fail_reasons,
            "strict_end_to_end": strict_enforced,
            "verdict": verdict,
            "packet_legality": packet_legality,
        }
        Path(metrics_json_path).write_text(json.dumps(blob, indent=2) + "\n")
        if verbose:
            print(f"\nWrote metrics JSON: {metrics_json_path}")

    progress.emit(
        "done",
        final_cosine=(end_to_end or {}).get("cos_sim"),
        rel_l2=(end_to_end or {}).get("rel_l2_error"),
        rel_max=(end_to_end or {}).get("rel_max_abs_error"),
        strict_pass=out["strict_pass"],
        elapsed_s=elapsed,
        stats=stats,
        coverage={k: v for k, v in coverage.items() if k != "nodes"},
        total_sched_packets=aggregate_metrics.get("total_sched_packets"),
        total_emu_packets=aggregate_metrics.get("total_emu_packets"),
        total_bytes_memory_traffic=aggregate_metrics.get("total_bytes_memory_traffic"),
        total_flops=aggregate_metrics.get("total_flops"),
        packetizer=packet_legality["packetizer"],
        packet_rtl_legal=packet_legality["rtl_legal"],
        packet_violating_rows=packet_legality["violating_rows"],
    )

    if layer_metrics_csv_path:
        p_csv = Path(layer_metrics_csv_path)
        write_layer_metrics_csv(p_csv, kernel_metrics)
        tpl_csv = p_csv.with_name(f"{p_csv.stem}_template_summary{p_csv.suffix}")
        write_template_summary_csv(tpl_csv, kernel_metrics)
        if verbose:
            print(f"\nWrote per-layer metrics CSV: {layer_metrics_csv_path}")
            print(f"Wrote template rollup CSV: {tpl_csv}")

    return out


def _resolve_transpose(ndim: int, args) -> tuple:
    """Convert transpose method args (dim0, dim1) to numpy axes tuple."""
    if ndim == 0:
        return ()  # A scalar transpose has no axes to permute.
    if len(args) >= 2:
        d0, d1 = int(args[0]), int(args[1])
        if d0 < 0:
            d0 += ndim
        if d1 < 0:
            d1 += ndim
        axes = list(range(ndim))
        axes[d0], axes[d1] = axes[d1], axes[d0]
        return tuple(axes)
    return tuple(range(ndim))



# ── CLI ──────────────────────────────────────────────────────────────────────

TRANSFORMER_MODELS = ("vit_micro", "gpt2_mlp", "gpt2_attn", "gpt2_block")


def load_model(name: str, scale: float = 0.01, *, tokens: Optional[int] = None,
               dim: Optional[int] = None, hidden: Optional[int] = None, blocks: int = 1):
    """Return ``(model, example_input, expected_output)``.

    ``expected_output`` is a synthetic MSE target of output shape, used by
    ``--training`` and backward schedules; forward-only validate ignores it.

    Size parameters: ``scale`` is the AlexNetSmall channel scale. ``tokens`` /
    ``dim`` / ``hidden`` set the transformer models' sequence length, width and
    MLP width (defaults 32 / 32 / 4*dim for GPT-2, 2*dim for ViT; ``dim`` must be
    a multiple of 32 for the LayerNorm kernel); ``blocks`` > 1 stacks GPT-2 blocks
    (``gpt2_block`` only). With the defaults every model is the one used by the
    committed baselines.
    """
    sized = any(v is not None for v in (tokens, dim, hidden)) or blocks != 1
    if sized and name not in TRANSFORMER_MODELS:
        raise ValueError(f"--tokens/--dim/--hidden/--blocks do not apply to model {name!r}")
    if blocks != 1 and name != "gpt2_block":
        raise ValueError("--blocks applies to gpt2_block only")
    if blocks < 1:
        raise ValueError("--blocks must be >= 1")
    n = 32 if tokens is None else int(tokens)
    d = 32 if dim is None else int(dim)
    if n < 1 or d < 32 or d % 32 != 0:
        raise ValueError(f"tokens={n}, dim={d}: need tokens >= 1 and dim a positive multiple of 32")
    if name == "basic":
        from model.basic import BasicModule
        return BasicModule(dim=32, depth=2), torch.randn(1, 32), torch.randn(1, 32)
    elif name == "alexnet_small":
        from model.alexnet_small import AlexNetSmall
        return (AlexNetSmall(scale=scale, num_classes=10),
                torch.randn(1, 3, 32, 32), torch.randn(1, 10))
    elif name == "layernorm_smoke":
        from model.layernorm_smoke import LayerNormSmoke
        return LayerNormSmoke(dim=32), torch.randn(1, 32), torch.randn(1, 32)
    elif name == "vit_micro":
        from model.vit_micro import ViTMicro
        # n_tokens=dim=32 matches kernels/flash_sdpa_n32d32.c (fused attention on emulator).
        m = ViTMicro(dim=d, n_tokens=n, hidden=hidden)
        return m, torch.randn(1, n, d), torch.randn(1, n, d)
    elif name == "gpt2_mlp":
        from model.gpt2_block import GPT2MLPBlock
        h = 4 * d if hidden is None else int(hidden)
        return GPT2MLPBlock(n_tokens=n, dim=d, hidden=h), torch.randn(n, d), torch.randn(n, d)
    elif name == "gpt2_attn":
        from model.gpt2_block import GPT2AttnBlock
        if hidden is not None:
            raise ValueError("--hidden does not apply to gpt2_attn")
        return GPT2AttnBlock(n_tokens=n, dim=d), torch.randn(n, d), torch.randn(n, d)
    elif name == "gpt2_block":
        from model.gpt2_block import GPT2Block, GPT2Stack
        h = 4 * d if hidden is None else int(hidden)
        if blocks == 1:
            m = GPT2Block(n_tokens=n, dim=d, hidden=h)
        else:
            m = GPT2Stack(n_blocks=blocks, n_tokens=n, dim=d, hidden=h)
        return m, torch.randn(n, d), torch.randn(n, d)
    else:
        raise ValueError(f"Unknown model: {name}")


def main():
    parser = argparse.ArgumentParser(description="Unified Atalla graph pipeline")
    parser.add_argument("--model", default="basic",
                        choices=["basic", "alexnet_small", "layernorm_smoke", "vit_micro",
                                 "gpt2_mlp", "gpt2_attn", "gpt2_block"])
    parser.add_argument("--seed", type=int, default=0,
                        help="torch/numpy RNG seed applied before load_model (weights + inputs).")
    parser.add_argument("--mode", default="both",
                        choices=["schedule", "validate", "both"])
    parser.add_argument("--scale", type=float, default=0.01,
                        help="AlexNetSmall channel scale (default 0.01).")
    parser.add_argument("--tokens", type=int, default=None,
                        help="Transformer models: sequence length N (default 32).")
    parser.add_argument("--dim", type=int, default=None,
                        help="Transformer models: model width D, a multiple of 32 (default 32).")
    parser.add_argument("--hidden", type=int, default=None,
                        help="Transformer models: MLP hidden width (default 4*D for gpt2_*, 2*D for vit_micro).")
    parser.add_argument("--blocks", type=int, default=1,
                        help="gpt2_block only: number of stacked blocks (default 1).")
    parser.add_argument("--out-dir", default="out/graph")
    parser.add_argument(
        "--verify-schedule", action="store_true",
        help="In schedule/both mode, compile and simulate the complete schedule, "
             "then compare kernel and final outputs with the traced BF16 PyTorch graph.",
    )
    parser.add_argument("--check-schedule", action="store_true",
                        help="List all unsupported operations/configurations without emitting or compiling a schedule.")
    parser.add_argument(
        "--export-kernel-bundle",
        metavar="DIR",
        default=None,
        help=(
            "During validate, copy first conv/relu/maxpool/matmul/add artifacts "
            "(.c, .s, .in, verify.json) into DIR/<op>_<node>/"
        ),
    )
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--metrics-json",
        metavar="PATH",
        default=None,
        help="After validate, write per-layer + aggregate poster metrics to PATH (JSON).",
    )
    parser.add_argument(
        "--layer-metrics-csv",
        metavar="PATH",
        default=None,
        help=(
            "After validate, write per-layer CSV plus *_template_summary.csv rollup "
            "(grouped by GEMM M×N×K or add/LN/softmax geometry). Includes byte %% "
            "split and flops/packet for GEMM-like layers."
        ),
    )
    parser.add_argument(
        "--validate-inputs",
        choices=("chained", "oracle"),
        default="chained",
        help=(
            "chained: prior emu output feeds the next op (end-to-end; per-layer cos is mixed). "
            "oracle: copy all ref activations into cache before each emulated op — "
            "per-layer output still vs ref, but final output can match even if matmuls do not."
        ),
    )
    parser.add_argument(
        "--strict-end",
        action="store_true",
        help=(
            "Default since 2026-11-29 (flag kept for compatibility). Chained-validate: "
            "require prediction/gradient cos >= 0.999 and "
            "prediction/loss/gradient rel_l2 <= 0.02, relmax <= 0.05; exit 1 otherwise. "
            "Missing or invalid training outputs also fail."
        ),
    )
    parser.add_argument(
        "--relaxed-end",
        action="store_true",
        help=(
            "Opt out of the strict end-to-end gate: a run that misses the strict "
            "thresholds prints RELAXED PASS and exits 0 as long as output cos > 0.95 "
            "(still exits 1 at or below 0.95). strict_pass in the metrics JSON is "
            "reported either way. Ignored when --strict-end is also given."
        ),
    )
    parser.add_argument(
        "--strict-intermediates",
        action="store_true",
        help=(
            "With --verify-schedule: also fail when an intermediate kernel output misses the "
            "strict thresholds. Default gates on graph outputs (prediction, loss, gradients) "
            "and prints intermediates over the threshold as warnings with their numbers."
        ),
    )
    parser.add_argument(
        "--strict-coverage", "--no-passthrough",
        dest="strict_coverage",
        action="store_true",
        help=(
            "Fail (exit 3) when any compute operator does not run on the simulator: host NumPy, "
            "skip overrides, or passthrough of PyTorch reference values. Host-side layout of "
            "chained values (flatten/transpose/eval dropout) is reported but allowed. "
            "Schedule mode has no host fallbacks, so it always satisfies this."
        ),
    )
    parser.add_argument(
            "--training",
            action="store_true",
            help=(
                "Generates backpropagation graph/code"
            ),
        )
    parser.add_argument(
        "--all-gradient-losses",
        action="store_true",
        help="During training validation, print metrics for every parameter gradient instead of only the worst.",
    )
    parser.add_argument(
        "--progress-jsonl",
        metavar="PATH",
        default=None,
        help=(
            "Append start/node_start/node_done/done/error JSON events to PATH, flushed per line "
            "(bench/ui/API_CONTRACT.md A). Env fallback: ATALLA_PROGRESS_JSONL."
        ),
    )
    parser.add_argument(
        "--overrides",
        metavar="PATH",
        default=None,
        help=(
            "Plan overrides JSON: {'global': {gelu_kernel, sdpa, add_numpy_threshold}, "
            "'nodes': {name: {backend: emulator|numpy|skip, kernel}}} "
            "(bench/ui/API_CONTRACT.md B). Env fallback: ATALLA_PLAN_OVERRIDES."
        ),
    )
    args = parser.parse_args()
    if args.verify_schedule and args.mode == "validate":
        parser.error("--verify-schedule requires --mode schedule or --mode both")
    if args.strict_intermediates and not args.verify_schedule:
        parser.error("--strict-intermediates requires --verify-schedule")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Right now, example_input and expected_output are just pytorch random tensors. However, eventually we want to have a real expected input
    # and expected output function so we can do real training
    try:
        model, example_input, expected_output = load_model(
            args.model, args.scale, tokens=args.tokens, dim=args.dim,
            hidden=args.hidden, blocks=args.blocks)
    except ValueError as exc:
        parser.error(str(exc))
    if args.model == "alexnet_small":
        model_size = {"scale": args.scale, "input": [1, 3, 32, 32]}
    elif args.model in TRANSFORMER_MODELS:
        model_size = {
            "tokens": 32 if args.tokens is None else args.tokens,
            "dim": 32 if args.dim is None else args.dim,
            "hidden": getattr(getattr(model, "mlp", model), "hidden", None) or args.hidden
                      or (getattr(model, "ff1").out_features if hasattr(model, "ff1") else None),
            "blocks": args.blocks,
            "heads": 1,
        }
        if args.model == "gpt2_block" and args.blocks > 1:
            model_size["hidden"] = model.blocks[0].mlp.hidden
        if args.model == "gpt2_attn":
            model_size["hidden"] = None
    else:
        model_size = None
    verbose = not args.quiet

    if args.training and expected_output is None:
        raise SystemExit(f"--training needs an expected_output target; model {args.model!r} returns None")

    progress_path = args.progress_jsonl or os.environ.get("ATALLA_PROGRESS_JSONL") or None
    overrides_path = args.overrides or os.environ.get("ATALLA_PLAN_OVERRIDES") or None
    progress = ProgressWriter(progress_path)
    try:
        if (args.training):
            gm = build_graph(model, example_input, verbose=verbose,
                include_backward=args.training, example_target=expected_output,
                loss_fn=nn.MSELoss(), overrides=overrides_path)
        else:
            gm = build_graph(model, example_input, verbose=verbose, overrides=overrides_path)
        if verbose and overrides_path:
            print(f"Plan overrides: {overrides_path} -> env {gm.meta.get('override_env')}")

        if args.check_schedule:
            issues = schedule_issues(gm)
            operations = Counter(op_for(n) for n in gm.graph.nodes
                                 if n.op not in ("placeholder", "get_attr", "output"))
            print("\nSchedule operations: " + ", ".join(f"{op}: {count}" for op, count in operations.items()))
            if issues:
                print("Unsupported:\n  - " + "\n  - ".join(issues))
                sys.exit(1)
            print("All graph operations/configurations have schedule adapters.")
            return

        vout: Optional[Dict] = None
        if args.mode in ("validate", "both"):
            vout = run_validate(
                gm,
                model,
                example_input,
                args.out_dir,
                verbose=verbose,
                kernel_bundle_dir=args.export_kernel_bundle,
                metrics_json_path=args.metrics_json,
                layer_metrics_csv_path=args.layer_metrics_csv,
                validate_inputs=args.validate_inputs,
                strict_end_to_end=bool(args.strict_end or not args.relaxed_end),
                training=args.training,
                expected_output=expected_output if args.training else None,
                all_gradient_losses=args.all_gradient_losses,
                progress=progress,
                model_name=args.model,
                strict_coverage=args.strict_coverage,
                model_size=model_size,
            )
        if vout and vout.get("verdict") == "fail":
            sys.exit(1)
        if vout and (vout.get("coverage") or {}).get("strict_pass") is False:
            print("ERROR: --strict-coverage: not every compute operator ran on the simulator "
                  "(see COVERAGE above).", file=sys.stderr)
            sys.exit(3)

        if args.mode == "both" and _runtime_kernels():
            # run_schedule refuses the runtime kernels (it composes the generated ones);
            # in the default --mode both, validate has run and the schedule step is skipped.
            print("NOTE: schedule step skipped: ATALLA_KERNEL_SOURCE=runtime supports "
                  "--mode validate only (the single-program schedule uses the generated kernels).")
        elif args.mode in ("schedule", "both"):
            import copy
            gm_sched = copy.deepcopy(gm)
            # In --mode both the validate pass already streamed the graph; only a pure
            # schedule run streams its (metric-less) node events.
            try:
                run_schedule(gm_sched, example_input, args.out_dir, verbose=verbose,
                             verify=args.verify_schedule,
                             expected_output=expected_output if args.training else None,
                             progress=progress if args.mode == "schedule" else None,
                             model_name=args.model,
                             strict_intermediates=args.strict_intermediates)
            except NotImplementedError as exc:
                # An operator/configuration without a schedule adapter is a capability
                # limit, not a crash: say which one and how to list them all.
                message = (f"single-program schedule is not available for --model {args.model}"
                           f"{' --training' if args.training else ''}: {exc}")
                progress.emit("error", message=message, node=progress.current_node, fatal=True)
                print(f"ERROR: {message}\n"
                      f"       Run with --check-schedule to list every unsupported operation, or use "
                      f"--mode validate for per-node validation.", file=sys.stderr)
                sys.exit(2)
            except ScheduleAccuracyError as exc:
                progress.emit("error", message=str(exc), node=progress.current_node, fatal=True)
                print(f"ERROR: {exc}", file=sys.stderr)
                sys.exit(1)
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001 - report then re-raise
        progress.emit("error", message=f"{type(exc).__name__}: {exc}", node=progress.current_node,
                      fatal=True)
        raise
    finally:
        progress.close()


if __name__ == "__main__":
    main()
