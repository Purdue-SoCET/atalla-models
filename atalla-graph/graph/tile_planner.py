"""Tile planner: compute tiling strategy per op and assign DRAM addresses.

Annotates each FX node with:
  node.meta['tile_config']  -- dict with tiling params per kernel type
  node.meta['dram_addr']    -- hex string of start address
  node.meta['dram_bytes']   -- allocation size in bytes
  node.meta['kernel_type']  -- one of the kernel builder names
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from functools import reduce
import operator
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.fx import GraphModule, Node

from .fx_capture import get_node_shape
from .overrides import gelu_method_from_env, add_numpy_threshold_from_env, runtime_kernels_from_env

VL = 32
TILE = 32
TILE_BYTES = TILE * TILE * 2  # 32x32 bf16 = 2KB
SP_SLOTS = 32


def _align(v: int, a: int) -> int:
    return int(math.ceil(v / a) * a)


def _get_module(gm: GraphModule, target: str) -> nn.Module:
    parts = target.split(".")
    mod = gm
    for p in parts:
        mod = getattr(mod, p)
    return mod


@dataclass
class TileConfig:
    kernel_type: str
    params: Dict = field(default_factory=dict)


def _plan_conv(node: Node, gm: GraphModule) -> TileConfig:
    """Plan a Conv2d -> im2col + tiled GEMM."""
    mod = _get_module(gm, node.target) if node.op == "call_module" else None
    input_shape = get_node_shape(node.args[0])  # (N, C_in, H, W)

    if mod is not None and isinstance(mod, nn.Conv2d):
        C_in = mod.in_channels
        C_out = mod.out_channels
        R, S = mod.kernel_size if isinstance(mod.kernel_size, tuple) else (mod.kernel_size, mod.kernel_size)
        stride = mod.stride[0] if isinstance(mod.stride, tuple) else mod.stride
        pad = mod.padding[0] if isinstance(mod.padding, tuple) else mod.padding
        H_in = input_shape[2] if input_shape else 1
        W_in = input_shape[3] if input_shape else 1
    else:
        # F.conv2d call_function
        H_in = input_shape[2] if input_shape and len(input_shape) == 4 else 1
        W_in = input_shape[3] if input_shape and len(input_shape) == 4 else 1
        weight_shape = get_node_shape(node.args[1])
        C_out = weight_shape[0] if weight_shape else 1
        C_in = weight_shape[1] if weight_shape else 1
        R = weight_shape[2] if weight_shape and len(weight_shape) >= 3 else 1
        S = weight_shape[3] if weight_shape and len(weight_shape) >= 4 else 1
        stride = node.kwargs.get("stride", node.args[3] if len(node.args) > 3 else 1)
        if isinstance(stride, (tuple, list)):
            stride = stride[0]
        pad = node.kwargs.get("padding", node.args[4] if len(node.args) > 4 else 0)
        if isinstance(pad, (tuple, list)):
            pad = pad[0]

    Ho = (H_in + 2 * pad - R) // stride + 1
    Wo = (W_in + 2 * pad - S) // stride + 1
    K_flat = R * S * C_in
    M = Ho * Wo
    N = C_out
    K = K_flat

    return TileConfig(
        kernel_type="conv",
        params=dict(
            H=H_in, W=W_in, C_in=C_in, C_out=C_out,
            R=R, S=S, stride=stride, pad=pad,
            Ho=Ho, Wo=Wo, M=M, N=N, K=K,
            M_tiles=math.ceil(M / TILE),
            N_tiles=math.ceil(N / TILE),
            K_tiles=math.ceil(K / TILE),
            has_bias=(mod.bias is not None) if mod else (len(node.args) >= 3 and node.args[2] is not None),
        ),
    )


def _plan_linear(node: Node, gm: GraphModule) -> TileConfig:
    """Plan a Linear -> tiled GEMM."""
    mod = _get_module(gm, node.target) if node.op == "call_module" else None
    if mod is not None and isinstance(mod, nn.Linear):
        K = mod.in_features
        N = mod.out_features
        has_bias = mod.bias is not None
    else:
        weight_shape = get_node_shape(node.args[1]) if len(node.args) > 1 else None
        if weight_shape and len(weight_shape) == 2:
            N, K = weight_shape
        else:
            input_shape = get_node_shape(node.args[0])
            K = input_shape[-1] if input_shape else 1
            N = 1
        has_bias = len(node.args) >= 3 and node.args[2] is not None

    in_shape = get_node_shape(node.args[0])
    if in_shape and len(in_shape) >= 1:
        M = _prod(in_shape[:-1])
    else:
        M = 1
    return TileConfig(
        kernel_type="fc",
        params=dict(
            M=M, N=N, K=K,
            M_tiles=math.ceil(M / TILE),
            N_tiles=math.ceil(N / TILE),
            K_tiles=math.ceil(K / TILE),
            has_bias=has_bias,
        ),
    )


def _plan_relu(node: Node) -> TileConfig:
    shape = get_node_shape(node.args[0])
    total = 1
    for d in (shape or [1]):
        total *= d
    width = min(total, VL)
    return TileConfig(
        kernel_type="relu",
        params=dict(total_elements=total, width=width),
    )


def _plan_gelu(node: Node, gm: GraphModule) -> TileConfig:
    shape = get_node_shape(node.args[0])
    total = 1
    for d in (shape or [1]):
        total *= d
    width = min(total, VL)
    mod = _get_module(gm, node.target) if node.op == "call_module" else None
    approximate = mod.approximate if isinstance(mod, nn.GELU) else node.kwargs.get("approximate", "none")
    if approximate not in ("none", "tanh"):
        raise ValueError("GELU approximate must be none or tanh")
    # Method resolved from ATALLA_GELU_KERNEL (overrides may rewrite it afterwards);
    # ``torch`` means the PyTorch BF16 reference (no emulator). ``piecewise`` (the
    # default with ATALLA_KERNEL_SOURCE=runtime) is the only method that reads
    # ``approximate``.
    method = gelu_method_from_env()
    return TileConfig(
        kernel_type="gelu",
        params=dict(total_elements=total, width=width, approximate=approximate,
                    method=method, use_numpy=(method == "torch")),
    )


def _plan_threshold_backward(node: Node) -> TileConfig:
    shape = get_node_shape(node)
    total = _prod(shape) if shape else 32
    return TileConfig(kernel_type="threshold_backward", params=dict(total_elements=total))


def _plan_sum_dim(node: Node) -> TileConfig:
    inp_shape = get_node_shape(node.args[0]) if node.args else None
    rank = len(inp_shape) if inp_shape else 0
    dims = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
    dims = [dims] if isinstance(dims, int) else dims
    dims = list(range(rank)) if not dims else sorted(d % rank for d in dims)
    count = len(dims)
    rows = _prod(inp_shape[:count]) if inp_shape else 1
    cols = _prod(inp_shape[count:]) if inp_shape else 1
    return TileConfig(kernel_type="sum_dim", params=dict(num_rows=rows, num_cols=cols,
                                                         reduced_dims=dims))


def _plan_mse_loss(node: Node) -> TileConfig:
    inp_shape = get_node_shape(node.args[0]) if node.args else None
    total = _prod(inp_shape) if inp_shape else 32
    return TileConfig(kernel_type="mse_loss", params=dict(total_elements=total))


def _plan_mse_loss_backward(node: Node) -> TileConfig:
    pred_index = 1 if len(node.args) >= 3 else 0
    inp_shape = get_node_shape(node.args[pred_index]) if node.args else None
    total = _prod(inp_shape) if inp_shape else 32
    return TileConfig(kernel_type="mse_loss_backward", params=dict(total_elements=total))


def _plan_batchnorm(node: Node) -> TileConfig:
    inp_shape = get_node_shape(node.args[0]) if node.args else None
    if inp_shape and len(inp_shape) >= 3:
        C = int(inp_shape[-3])
        spatial = _prod(inp_shape[-2:])
    elif inp_shape and len(inp_shape) == 2:
        C = int(inp_shape[0])
        spatial = int(inp_shape[1])
    else:
        C = 1
        spatial = _prod(inp_shape) if inp_shape else 32
    return TileConfig(kernel_type="batchnorm", params=dict(channels=C, spatial_elements=spatial))


def _plan_upsample(node: Node) -> TileConfig:
    inp_shape = get_node_shape(node.args[0]) if node.args else None
    if inp_shape and len(inp_shape) >= 3:
        C = int(inp_shape[-3])
        H = int(inp_shape[-2])
        W = int(inp_shape[-1])
    else:
        C, H, W = 1, 4, 8
    return TileConfig(kernel_type="upsample", params=dict(channels=C, H_in=H, W_in=W))


def _pool_pair(value):
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError("MaxPool2d parameters must have two spatial dimensions")
        return tuple(int(v) for v in value)
    return (int(value), int(value))


def _plan_maxpool_pooling(node: Node, gm: GraphModule) -> TileConfig:
    """MaxPool2d for kernels/pooling_nchw_max.c (``ATALLA_KERNEL_SOURCE=runtime``):
    batch, padding, dilation and ceil mode; ``pool``/``stride`` are (h, w) pairs."""
    mod = _get_module(gm, node.target) if node.op == "call_module" else None
    input_shape = get_node_shape(node.args[0])
    if input_shape is None or len(input_shape) not in (3, 4):
        raise NotImplementedError("MaxPool2d requires CHW or NCHW input metadata")
    N, C, H, W = (1, *input_shape) if len(input_shape) == 3 else input_shape

    def argument(index, name, default):
        return node.args[index] if len(node.args) > index else node.kwargs.get(name, default)

    if isinstance(mod, nn.MaxPool2d):
        kernel, stride = mod.kernel_size, mod.stride
        padding, dilation = mod.padding, mod.dilation
        ceil_mode, return_indices = mod.ceil_mode, mod.return_indices
    else:
        kernel = argument(1, "kernel_size", 3)
        stride = argument(2, "stride", None)
        padding = argument(3, "padding", 0)
        dilation = argument(4, "dilation", 1)
        ceil_mode = argument(5, "ceil_mode", False)
        return_indices = argument(6, "return_indices", False)
    if return_indices or node.target is torch.nn.functional.max_pool2d_with_indices:
        raise NotImplementedError("MaxPool2d return_indices is not supported by the values-only kernel")
    kernel = _pool_pair(kernel)
    stride = _pool_pair(kernel if stride is None else stride)
    padding, dilation = _pool_pair(padding), _pool_pair(dilation)
    output = []
    for size, k, step, pad, dil in zip((H, W), kernel, stride, padding, dilation):
        numerator = size + 2 * pad - dil * (k - 1) - 1
        extent = (numerator + (step - 1 if ceil_mode else 0)) // step + 1
        if ceil_mode and (extent - 1) * step >= size + pad:
            extent -= 1
        output.append(extent)
    return TileConfig(kernel_type="maxpool", params=dict(
        batch=N, channels=C, H=H, W=W, pool=kernel, stride=stride,
        padding=padding, dilation=dilation, ceil_mode=bool(ceil_mode),
        H_out=output[0], W_out=output[1], use_numpy=False,
    ))


def _plan_maxpool_tiled(node: Node, gm: GraphModule) -> TileConfig:
    """MaxPool2d for the generated tiled kernel (default): square window, padding=0,
    dilation=1, ceil_mode=False; ``pool``/``stride`` are ints."""
    mod = _get_module(gm, node.target) if node.op == "call_module" else None
    input_shape = get_node_shape(node.args[0])

    # The tiled kernel returns values only.  A pool that asks for indices would
    # otherwise be planned as a plain max-pool and hand its consumer one tensor
    # where it expects a (values, indices) pair.
    if isinstance(mod, nn.MaxPool2d):
        return_indices = mod.return_indices
    else:
        return_indices = node.args[6] if len(node.args) > 6 else node.kwargs.get("return_indices", False)
    if return_indices or node.target is torch.nn.functional.max_pool2d_with_indices:
        raise NotImplementedError(
            f"maxpool node {node.name}: return_indices is not supported; the generated "
            "max-pool kernel produces values only"
        )

    if mod is not None and isinstance(mod, nn.MaxPool2d):
        pool = mod.kernel_size if isinstance(mod.kernel_size, int) else mod.kernel_size[0]
        stride = mod.stride if isinstance(mod.stride, int) else mod.stride[0]
    else:
        pool = node.args[1] if len(node.args) > 1 else node.kwargs.get("kernel_size", 3)
        stride = node.args[2] if len(node.args) > 2 else node.kwargs.get("stride", pool)
        if stride is None:
            stride = pool
        if isinstance(pool, (tuple, list)):
            pool = pool[0]
        if isinstance(stride, (tuple, list)):
            stride = stride[0]

    C = input_shape[1] if input_shape and len(input_shape) == 4 else 1
    H = input_shape[2] if input_shape and len(input_shape) == 4 else 1
    W = input_shape[3] if input_shape and len(input_shape) == 4 else 1

    if mod is not None and isinstance(mod, nn.MaxPool2d):
        extras = dict(padding=mod.padding, dilation=mod.dilation, ceil_mode=mod.ceil_mode)
    else:
        extras = dict(
            padding=node.args[3] if len(node.args) > 3 else node.kwargs.get("padding", 0),
            dilation=node.args[4] if len(node.args) > 4 else node.kwargs.get("dilation", 1),
            ceil_mode=node.args[5] if len(node.args) > 5 else node.kwargs.get("ceil_mode", False),
        )
    _flat = lambda v: tuple(v) if isinstance(v, (tuple, list)) else (v,)
    if any(x != 0 for x in _flat(extras["padding"])) or any(x != 1 for x in _flat(extras["dilation"])) \
            or extras["ceil_mode"]:
        raise NotImplementedError(
            f"maxpool node {node.name}: padding={extras['padding']} dilation={extras['dilation']} "
            f"ceil_mode={extras['ceil_mode']} is not supported by the maxpool kernel or its NumPy "
            "fallback (only padding=0, dilation=1, ceil_mode=False)"
        )

    H_out = (H - pool) // stride + 1
    W_out = (W - pool) // stride + 1
    # The kernel tiles rows and columns, so any H/W runs on the emulator. The
    # only hard limit is that one pooling window fits in the 32-row scratchpad.
    use_numpy = (pool > VL)

    return TileConfig(
        kernel_type="maxpool",
        params=dict(
            H=H, W=W, channels=C,
            pool=pool, stride=stride,
            H_out=H_out, W_out=W_out,
            use_numpy=use_numpy,
            **({"numpy_reason": f"maxpool pool={pool} > {VL}: window does not fit one scratchpad"}
               if use_numpy else {}),
        ),
    )


def _plan_maxpool(node: Node, gm: GraphModule) -> TileConfig:
    if runtime_kernels_from_env():
        return _plan_maxpool_pooling(node, gm)
    return _plan_maxpool_tiled(node, gm)


def _softmax_axis(node: Node, gm: GraphModule) -> int:
    """0-based axis index for softmax (default last dim)."""
    shape = get_node_shape(node.args[0])
    ndim = len(shape) if shape else 1
    if node.op == "call_module":
        mod = _get_module(gm, node.target)
        if isinstance(mod, nn.Softmax):
            dim = int(mod.dim)
        elif len(node.args) >= 2 and isinstance(node.args[1], int):
            dim = int(node.args[1])
        else:
            dim = int(node.kwargs.get("dim", -1))
    elif len(node.args) >= 2 and isinstance(node.args[1], int):
        dim = int(node.args[1])
    else:
        dim = int(node.kwargs.get("dim", -1))
    if dim < 0:
        dim += ndim
    return max(0, min(dim, ndim - 1))


def _plan_softmax(node: Node, gm: GraphModule) -> TileConfig:
    shape = get_node_shape(node.args[0])
    if not shape:
        return TileConfig(
            kernel_type="softmax",
            params=dict(num_rows=1, row_len=1),
        )
    dim = _softmax_axis(node, gm)
    row_len = int(shape[dim])
    num_rows = _prod(shape) // row_len
    # Rows up to 32 use one vector; rows up to 1024 (one 32-row scratchpad tile) use
    # the wide-row kernel on the last axis. emit_softmax falls back to PyTorch beyond
    # that, or for a wide row on a non-last axis.
    ndim = len(shape)
    use_numpy = row_len > 32 * TILE or (row_len > 32 and dim != ndim - 1)
    params = dict(num_rows=num_rows, row_len=row_len, softmax_dim=dim, use_numpy=use_numpy)
    if use_numpy:
        params["numpy_reason"] = (
            f"softmax row_len={row_len} > {32 * TILE}: a row does not fit one scratchpad tile"
            if row_len > 32 * TILE else
            f"softmax row_len={row_len} > 32 on axis {dim} of {ndim}: wide rows only on the last axis")
    return TileConfig(kernel_type="softmax", params=params)


def _plan_add(node: Node) -> TileConfig:
    shape = get_node_shape(node)
    total = 1
    for d in (shape or [1]):
        total *= d
    # Multi-tile adds (> 1024 elements, i.e. more than one 32x32 scratchpad tile)
    # run on the emulator by default since the ``kernels/add.py`` tile-stride fix
    # (the old failure was a compiler addi_s immediate overflow, see
    # docs/add_kernel_multitile_fix.md). ``ATALLA_FFN_ADD_NUMPY=1`` restores the
    # previous behaviour (adds > 1024 elements on NumPy); ``0``/unset = emulator.
    # ``ATALLA_FFN_ADD_NUMPY_THRESHOLD=N`` (set by the ``add_numpy_threshold`` override)
    # generalises the 1024 cut-off.
    threshold = add_numpy_threshold_from_env()
    use_numpy = threshold is not None and total > threshold
    return TileConfig(
        kernel_type="add",
        params=dict(total_elements=total, use_numpy=use_numpy, numpy_threshold=threshold),
    )


def _plan_mul(node: Node) -> TileConfig:
    shape = get_node_shape(node)
    total = 1
    for d in (shape or [1]):
        total *= d
    return TileConfig(
        kernel_type="mul",
        params=dict(total_elements=total),
    )


def _plan_sdpa(node: Node, gm: GraphModule) -> TileConfig:
    """Fused attention: Q,K,V (B, N, D) -> (B, N, D)."""
    if not node.args or not isinstance(node.args[0], Node):
        return TileConfig(
            kernel_type="atalla_sdpa",
            params=dict(B=1, N=1, D=1, use_flash=False, use_numpy=True, inv_sqrt_d=1.0),
        )
    qs = get_node_shape(node.args[0])
    if not qs or len(qs) < 2:
        return TileConfig(
            kernel_type="atalla_sdpa",
            params=dict(B=1, N=1, D=1, use_flash=False, use_numpy=True, inv_sqrt_d=1.0),
        )
    d_last = int(qs[-1])
    n_head = int(qs[-2])
    b = _prod(qs[:-2]) if len(qs) > 2 else 1
    # ATALLA_SDPA_FLASH=1 → flash_sdpa_n32d32.c (N=D=32, B=1); else NumPy ref in emitter.
    use_flash = (
        os.environ.get("ATALLA_SDPA_FLASH", "0") == "1"
        and b == 1
        and n_head == 32
        and d_last == 32
    )
    mod = _get_module(gm, node.target) if node.op == "call_module" else None
    inv = float(getattr(mod, "inv_sqrt_d", 1.0 / (d_last ** 0.5)))
    return TileConfig(
        kernel_type="atalla_sdpa",
        params=dict(
            B=b,
            N=n_head,
            D=d_last,
            use_flash=use_flash,
            use_numpy=(not use_flash),
            inv_sqrt_d=inv,
        ),
    )


def _plan_matmul(node: Node) -> TileConfig:
    lhs_shape = get_node_shape(node.args[0])
    rhs_shape = get_node_shape(node.args[1])
    M = lhs_shape[-2] if lhs_shape and len(lhs_shape) >= 2 else 1
    K = lhs_shape[-1] if lhs_shape else 1
    N = rhs_shape[-1] if rhs_shape and len(rhs_shape) >= 2 else 1
    return TileConfig(
        kernel_type="matmul",
        params=dict(
            M=M, N=N, K=K,
            M_tiles=math.ceil(M / TILE),
            N_tiles=math.ceil(N / TILE),
            K_tiles=math.ceil(K / TILE),
        ),
    )


def _plan_flatten(node: Node) -> TileConfig:
    return TileConfig(kernel_type="flatten", params={})


def _plan_adaptive_avg_pool(node: Node) -> TileConfig:
    shape = get_node_shape(node.args[0])
    C = shape[1] if shape and len(shape) >= 2 else 1
    # emit_node always evaluates adaptive_avg_pool with PyTorch (no AtallaC kernel yet).
    return TileConfig(kernel_type="adaptive_avg_pool", params=dict(channels=C, use_numpy=True))


def _prod(xs) -> int:
    return int(reduce(operator.mul, xs, 1))


def _plan_layernorm(node: Node, gm: GraphModule) -> TileConfig:
    """Layer norm over trailing dims ``normalized_shape``; M = product of leading dims."""
    inp_shape = get_node_shape(node.args[0])
    eps = 1e-5

    if node.op == "call_module":
        mod = _get_module(gm, node.target)
        ns = tuple(int(x) for x in mod.normalized_shape)
        eps = float(getattr(mod, "eps", 1e-5))
    else:
        ns_arg = node.args[1]
        if isinstance(ns_arg, (tuple, list)):
            ns = tuple(int(x) for x in ns_arg)
        elif isinstance(ns_arg, int):
            ns = (ns_arg,)
        else:
            ns = (inp_shape[-1],) if inp_shape else (1,)
        if "eps" in node.kwargs:
            eps = float(node.kwargs["eps"])
        elif len(node.args) > 4 and not isinstance(node.args[4], Node):
            eps = float(node.args[4])

    d_norm = _prod(ns)
    nd = len(ns)
    if inp_shape is None or len(inp_shape) < nd:
        m_groups = 1
    else:
        m_groups = _prod(inp_shape[:-nd])

    # emit_layernorm uses AtallaC only when D is a non-zero multiple of 32.
    use_hw = (d_norm % 32 == 0) and d_norm >= 32
    return TileConfig(
        kernel_type="layernorm",
        params=dict(M=m_groups, D=d_norm, eps=eps, normalized_dims=nd, use_numpy=(not use_hw)),
    )


def _tensor_outputs(meta, path=()):
    """Yield tensor metadata leaves, including tuple-valued backward outputs."""
    if hasattr(meta, "shape") and hasattr(meta, "dtype"):
        yield path, meta
    elif isinstance(meta, (tuple, list)):
        for index, child in enumerate(meta):
            yield from _tensor_outputs(child, path + (index,))
    elif isinstance(meta, dict):
        for key, child in meta.items():
            yield from _tensor_outputs(child, path + (key,))


def _tensor_output_bytes(meta) -> int:
    count = math.prod(int(d) for d in meta.shape)
    element_bytes = torch.empty((), dtype=meta.dtype).element_size()
    return max(TILE_BYTES, _align(count * element_bytes, TILE_BYTES))


def _output_bytes(node: Node) -> int:
    outputs = list(_tensor_outputs(node.meta.get("tensor_meta")))
    if outputs:
        return sum(_tensor_output_bytes(meta) for _, meta in outputs)
    return TILE_BYTES


def plan_tiles(gm: GraphModule) -> GraphModule:
    """Walk nodes topologically and annotate tile configs + DRAM addresses."""
    next_addr = 0x1000  # leave space for address tables at low memory

    for node in gm.graph.nodes:
        atalla_op = node.meta.get("atalla_op")

        tc: Optional[TileConfig] = None

        if atalla_op == "conv":
            tc = _plan_conv(node, gm)
        elif atalla_op == "linear":
            tc = _plan_linear(node, gm)
        elif atalla_op == "relu":
            tc = _plan_relu(node)
        elif atalla_op == "maxpool":
            tc = _plan_maxpool(node, gm)
        elif atalla_op == "softmax":
            tc = _plan_softmax(node, gm)
        elif atalla_op == "add":
            tc = _plan_add(node)
        elif atalla_op == "matmul":
            tc = _plan_matmul(node)
        elif atalla_op == "mul":
            tc = _plan_mul(node)
        elif atalla_op == "atalla_sdpa":
            tc = _plan_sdpa(node, gm)
        elif atalla_op in ("flatten", "dropout", "transpose", "permute", "contiguous", "detach", "expand"):
            tc = _plan_flatten(node)
        elif atalla_op == "adaptive_avg_pool":
            tc = _plan_adaptive_avg_pool(node)
        elif atalla_op == "layernorm":
            tc = _plan_layernorm(node, gm)
        elif atalla_op == "gelu":
            tc = _plan_gelu(node, gm)
        elif atalla_op in ("threshold_backward", "aten.threshold_backward.default"):
            tc = _plan_threshold_backward(node)
        elif atalla_op in ("sum_dim", "aten.sum.dim_IntList"):
            tc = _plan_sum_dim(node)
        elif atalla_op in ("mse_loss", "aten.mse_loss.default"):
            tc = _plan_mse_loss(node)
        elif atalla_op in ("mse_loss_backward", "aten.mse_loss_backward.default"):
            tc = _plan_mse_loss_backward(node)
        elif atalla_op == "batchnorm":
            tc = _plan_batchnorm(node)
        elif atalla_op == "upsample":
            tc = _plan_upsample(node)
        elif atalla_op == "avgpool":
            tc = TileConfig(kernel_type="avgpool", params={})

        if tc is not None:
            node.meta["tile_config"] = tc
            node.meta["kernel_type"] = tc.kernel_type
        elif gm.meta.get("include_backward") and node.op in (
            "call_function", "call_method", "call_module"
        ):
            # Capture and allocate new operations without pretending a kernel
            # implementation or hardware tiling strategy already exists.
            node.meta["tile_config"] = TileConfig(
                kernel_type=atalla_op, params={"pending": True}
            )
            node.meta["kernel_type"] = atalla_op
            node.meta["requires_kernel"] = True

        if node.op == "output":
            continue

        nbytes = _output_bytes(node)
        aligned = _align(next_addr, TILE_BYTES)
        node.meta["dram_addr"] = aligned
        node.meta["dram_bytes"] = nbytes
        if gm.meta.get("include_backward"):
            offset = aligned
            outputs = []
            for path, meta in _tensor_outputs(node.meta.get("tensor_meta")):
                size = _tensor_output_bytes(meta)
                outputs.append(dict(
                    path=path, shape=tuple(meta.shape), dtype=str(meta.dtype),
                    dram_addr=offset, dram_bytes=size,
                ))
                offset += size
            node.meta["dram_outputs"] = outputs
        next_addr = aligned + nbytes

    if gm.meta.get("include_backward"):
        gm.meta["pending_kernel_ops"] = sorted({
            n.meta["atalla_op"] for n in gm.graph.nodes
            if n.meta.get("requires_kernel")
        })

    gm.graph.lint()
    gm.recompile()
    return gm
