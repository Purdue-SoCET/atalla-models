"""C emitter: generate AtallaC source for each FX graph op.

Generates parameterized AtallaC that uses the same ADDR_TABLE / DRAM layout
conventions as asm_emitter.py, but outputs .c files for the ppci compiler
instead of raw assembly.

**Where scheduling / packetization actually live (verified stack)**

1. **Atalla-graph** — Graph-level work: tiling, memory allocation, lowering FX nodes
   to kernel calls or AtallaC. That is **op / kernel ordering**, not VLIW packets.
   ``scripts/generate_schedule`` emits a **sequential C** file that calls kernels in
   graph order; it does not emit instruction packets.

2. **PPCI (``ppci atalla_cc``)** — IR → assembly text ``.s``. The backend may emit
   **four-wide groups** from ``buckets_by_block`` (``_emit_packets_from_buckets``) when
   that schedule structure exists; otherwise it emits a **linear** instruction list.
   That compiler-side grouping is **not** the same pass as ``build_compiler``'s
   latency + port rules, and it is **not** what the functional simulator runs as a
   separate “second scheduler.”

3. **Packetization at assemble time** (before emulation), selected by
   ``ATALLA_PACKETIZER`` (``codegen/packet_legality.py``):

   * ``compiler`` (default) — ``build_compiler.compile_packetized_asm`` hands the
     parsed ``.s`` to the compiler's own ``ppci.arch.atalla.packetizer``: one
     instruction per scalar execute unit, register-file read-port limits, control
     flow alone in its packet, latency-stall rows.  This is the packetizer
     ``atalla_cc -p`` and the ELF path use, and its rows pass the compiler's
     ``ci/packet_legality.py`` and atalla-sim's RTL packet contract.
   * ``legacy`` — ``build_compiler.compile_asm`` -> ``schedule_program``.  Only
     limits a row to one vector op and one memory op, so it packs several
     scalar-ALU ops into one row, which the RTL drops.  Explicit opt-in; runs are
     stamped ``rtl_legal: false``.

   Either way the result is the final packet rows, encoded into the ``.in``
   instruction section, and every image is audited.

4. **``functional_sim.run``** — Loads the **already packetized** image, advances ``PC``
   one **packet row** at a time, ``decode_packet`` splits the row into slots, and
   executes them. It does **not** re-run a latency scheduler; it replays the static
   schedule.

Rules and RTL citations: ``docs/packet_legality.md``.
"""
from __future__ import annotations

import importlib.util
import math
import os
import re
import struct
from collections import Counter
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from torch.fx import GraphModule, Node

_models_root = Path(__file__).resolve().parents[2]
_workspace_root = Path(__file__).resolve().parents[3]
_FUNC_SIM = Path(os.environ.get("ATALLA_SIM_PATH", ""))
if not (_FUNC_SIM / "src").exists():
    for cand in (_models_root / "functional_sim", _workspace_root / "atalla-functional-sim", _workspace_root / "functional_sim"):
        if (cand / "src").exists():
            _FUNC_SIM = cand
            break
_FUNC_KERNELS = _FUNC_SIM / "kernels"
for _p in (_FUNC_SIM, _FUNC_KERNELS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _load_emit_kernels():
    """Graph AtallaC kernels; must not use top-level name `kernels` (functional_sim has its own)."""
    name = "_atalla_emit_kernels"
    if name in sys.modules:
        return sys.modules[name]
    root = Path(__file__).resolve().parent.parent / "kernels"
    spec = importlib.util.spec_from_file_location(
        name, root / "__init__.py", submodule_search_locations=[str(root)]
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_ek = _load_emit_kernels()
ADDR_TABLE = _ek.ADDR_TABLE
TILE = _ek.TILE
sdma_ctl_val = _ek.sdma_ctl_val
sdma_ctl_expr = _ek.sdma_ctl_expr
# Runtime configuration ABI of the standalone C kernels (kernels/common.py) and the
# switch between them and the generated sources (ATALLA_KERNEL_SOURCE, default
# ``generated``; ``runtime`` = standalone .c files configured through config memory).
kernel_config = _ek.common
_runtime_kernels = _ek.runtime_kernels
_gemm_c = _ek.gemm_c
_relu_c = _ek.relu_c
_softmax_c = _ek.softmax_c
_softmax_c_batched = _ek.softmax_c_batched
_softmax_c_rows_wide = _ek.softmax_c_rows_wide
_softmax_wide_vectors = _ek.softmax_wide_vectors
SOFTMAX_WIDE_MAX_ROW = _ek.SOFTMAX_WIDE_MAX_ROW
SOFTMAX_PAD_VALUE = _ek.SOFTMAX_PAD_VALUE
_maxpool_c = _ek.maxpool_c
_maxpool_tiling = _ek.maxpool_tiling
_add_c = _ek.add_c
_mul_c = _ek.mul_c
_layernorm_c = _ek.layernorm_c
_threshold_backward_c = _ek.threshold_backward_c
_sum_dim_c = _ek.sum_dim_c
_mse_loss_c = _ek.mse_loss_c
_mse_loss_backward_c = _ek.mse_loss_backward_c

_COMPILER = Path(os.environ.get("ATALLA_COMPILER_PATH", ""))
if not (_COMPILER / "atalla_cc").exists():
    for cand in (_models_root / "aihw-ppci-compiler", _workspace_root / "aihw-ppci-compiler"):
        if (cand / "atalla_cc").exists():
            _COMPILER = cand
            break

from build import DRAMWriter, render_testfile
from build_conv_tiled import im2col
import build_compiler as _bc

from codegen import packet_legality as _pl

_pl.configure(compiler=_COMPILER, sim=_FUNC_SIM)

from graph.tile_planner import TileConfig
from graph.fx_capture import get_node_shape


def _to_bf16_array(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().float().cpu().numpy()


def _constant_tensor(gm: GraphModule, node: Node) -> Optional[torch.Tensor]:
    """Real tensor behind a constant graph input, or None.

    ``get_attr`` nodes are read from the module. ``node.meta['val']`` is only a
    fallback, and never when it is a tracing placeholder: make_fx (backward
    capture) stores FakeTensors there, which carry shape/dtype but no data.
    """
    if getattr(node, "op", None) == "get_attr":
        attr = gm
        for part in node.target.split("."):
            attr = getattr(attr, part)
        if isinstance(attr, torch.Tensor):
            return attr
    val = getattr(node, "meta", {}).get("val")
    if isinstance(val, torch.Tensor) and type(val) in (torch.Tensor, torch.nn.Parameter):
        return val
    return None


def _get_module(gm: GraphModule, target: str):
    parts = target.split(".")
    mod = gm
    for p in parts:
        mod = getattr(mod, p)
    return mod


def _fmt_plan_dram(maybe: object) -> str:
    if isinstance(maybe, int):
        return f"0x{maybe:x} ({maybe})"
    return repr(maybe)


def _emit_addr_debug(phase: str, node: Node, **kwargs: object) -> None:
    """Set ATALLA_EMIT_ADDR_DEBUG=1 to compare per-kernel GMEM vs tile_planner dram_addr.

    In ``run_graph`` validate, each .in is independent: the previous op's result is
    read into ``activation_cache``, then the next op **re-encodes** that tensor at
    its own A_GMEM (e.g. 0x1000 for linear). The planner's ``node.meta['dram_addr']``
    is for the unified schedule / ``allocate_memory`` path, not the address inside
    each per-node kernel image.
    """
    v = os.environ.get("ATALLA_EMIT_ADDR_DEBUG", "").strip().lower()
    if v not in ("1", "true", "yes", "y"):
        return
    pl = _fmt_plan_dram(node.meta.get("dram_addr", "?"))
    parts = [f"[ATALLA_EMIT_ADDR_DEBUG] {phase}", f"node={node.name!r}", f"this_node_plan={pl}"]
    for k, val in kwargs.items():
        if k.endswith("plan_dram") and isinstance(val, int):
            val = _fmt_plan_dram(val)
        parts.append(f"{k}={val!r}")
    print("  ".join(parts), flush=True)


class LayerEmission:
    __slots__ = ("c_source", "instr_text", "dram", "output_addr", "output_shape",
                 "output_elements", "skip_emulator", "numpy_result", "maxpool_post",
                 "conv_post", "softmax_post", "pad_crop", "sched_packets", "sched_slots_filled",
                 "sched_slot_efficiency", "sched_slot_histogram", "layer_metrics", "packetizer",
                 "packet_legality")

    def __init__(self):
        self.c_source: str = ""
        self.instr_text: str = ""
        self.dram: DRAMWriter = DRAMWriter()
        self.output_addr: int = 0
        self.output_shape: Tuple[int, ...] = ()
        self.output_elements: int = 0
        self.skip_emulator: bool = False
        self.numpy_result: Optional[np.ndarray] = None
        # Retained for the legacy maxpool diagnostic; active graph pooling is complete.
        self.maxpool_post: Optional[dict] = None
        self.conv_post: Optional[dict] = None
        # Set when the emitter permuted the softmax axis to last: run_graph restores it.
        self.softmax_post: Optional[dict] = None
        # (Mp, Np, M, N) when the output is stored on a padded grid in DRAM (GEMM
        # tile grid, wide-row softmax): the raw read-back is (Mp, Np) row-major
        # and the logical result is [:M, :N].
        self.pad_crop: Optional[Tuple[int, int, int, int]] = None
        # Filled by compile_and_assemble() from build_compiler VLIW schedule (static program).
        self.sched_packets: int = 0
        self.sched_slots_filled: int = 0
        self.sched_slot_efficiency: float = 0.0
        self.sched_slot_histogram: Dict[str, int] = {}
        # Packetizer that scheduled the image and its legality audit
        # (codegen/packet_legality.py); None until compile_and_assemble() ran.
        self.packetizer: Optional[str] = None
        self.packet_legality: Optional[Dict[str, Any]] = None
        # Logical dims / byte estimates for CSV export (run_graph); not used by compiler.
        self.layer_metrics: Dict[str, Any] = {}


def _align_data(nbytes: int) -> int:
    return int(math.ceil(nbytes / 0x1000) * 0x1000) + 0x1000


def _gemm_k_stride(K: int) -> int:
    """Row stride for A and W' in DRAM (pad inner dim to a TILE multiple)."""
    k = max(int(K), 1)
    return int(math.ceil(k / TILE) * TILE)


def _padded_gemm_a(A: np.ndarray, K: int) -> np.ndarray:
    """Left-hand GEMM operand as ``(M, k_stride)`` with tail columns zero."""
    A = np.asarray(A, dtype=np.float32)
    M = int(A.shape[0])
    ks = _gemm_k_stride(K)
    buf = np.zeros((M, ks), dtype=np.float32)
    buf[:, :K] = A[:, :K]
    return buf


def _write_runtime_params(img: DRAMWriter, values):
    """Write typed configuration words consumed by the standalone C kernels.

    Only with ``ATALLA_KERNEL_SOURCE=runtime``: the generated kernels carry their
    dimensions as literals and never read these words, so the default images stay
    byte-identical to close/fa26-final.
    """
    if not _runtime_kernels():
        return
    for offset, value in values.items():
        if isinstance(value, float):
            img.f32(ADDR_TABLE + offset, value)
        else:
            img.u32(ADDR_TABLE + offset, int(value) & 0xFFFFFFFF)


def _elementwise_rows(total: int, width: int) -> int:
    """Rows of ``width`` an elementwise image owns for ``total`` elements.

    The standalone kernels walk whole scratchpad tiles, so their image is padded to
    a multiple of the tile's row count; the generated kernels keep the exact count.
    """
    if _runtime_kernels():
        return kernel_config.padded_elementwise_rows(total, width)
    return math.ceil(total / width)


def _write_gemm_params(img: DRAMWriter, A_GMEM: int, W_GMEM: int, C_GMEM: int,
                       M: int, N: int, K: int, Z_GMEM: int):
    M_tiles = math.ceil(M / TILE)
    N_tiles = math.ceil(N / TILE)
    K_tiles = math.ceil(K / TILE)
    k_stride = _gemm_k_stride(K)
    img.u32(ADDR_TABLE + 0, A_GMEM)
    img.u32(ADDR_TABLE + 4, W_GMEM)
    img.u32(ADDR_TABLE + 8, C_GMEM)
    img.u32(ADDR_TABLE + 12, M)
    img.u32(ADDR_TABLE + 16, N)
    img.u32(ADDR_TABLE + 20, k_stride)
    img.u32(ADDR_TABLE + 24, M_tiles)
    img.u32(ADDR_TABLE + 28, N_tiles)
    img.u32(ADDR_TABLE + 32, K_tiles)
    img.u32(ADDR_TABLE + 36, TILE)
    img.u32(ADDR_TABLE + 40, Z_GMEM)
    _write_runtime_params(img, kernel_config.gemm_params(M, N, K))


# ---------------------------------------------------------------------------
# Vector-spill band (compiler ABI)
#
# ``main``'s prologue, as generated by the ppci atalla backend, sets the vector
# spill stack pointer x32 (and frame pointer x33) to the constant 2,000,000
# (aihw-ppci-compiler ``ppci/arch/atalla/arch.py``: ``self.scpad_fp_start =
# 2000000``; emitted as ``lui_s x32, 15625``).  Every vector the register
# allocator spills is then stored at ``x33 - 64 * k``, i.e. in the bytes just
# below DRAM address 2,000,000, whatever the harness wrote to x33 before the
# run.  A per-node DRAM image that covers that address has its data overwritten
# by spills (AlexNetSmall scale 1.0 ``conv2d_3``: 160 BF16 cells of weight row
# 286 at 0x1E8340..0x1E847F; docs/size_limits_2026-11-29.md).
#
# Operand buffers are therefore never placed across the band
# [VEC_SPILL_LO, VEC_SPILL_HI) (:func:`_place`), and ``compile_and_assemble``
# refuses any image that has data inside it (:func:`check_vector_spill_band`).
# ---------------------------------------------------------------------------
VEC_SPILL_TOP = 2_000_000
VEC_SPILL_LO = 0x1E0000   # 33,920 bytes (530 vector slots) below the top
VEC_SPILL_HI = 0x1E9000   # first 4 KiB boundary above the top


def _place(addr: int, nbytes: int) -> int:
    """``addr``, or ``VEC_SPILL_HI`` if ``[addr, addr + nbytes)`` would touch the spill band."""
    addr = int(addr)
    if addr < VEC_SPILL_HI and addr + int(nbytes) > VEC_SPILL_LO:
        return VEC_SPILL_HI
    return addr


_SPILL_LUI_RE = re.compile(r"^\s*lui_s\s+x32\s*,\s*(\d+)\s*$", re.MULTILINE)
_SPILL_ADDI_RE = re.compile(r"^\s*addi_s\s+x32\s*,\s*x32\s*,\s*(-?\d+)\s*$", re.MULTILINE)
_SPILL_FRAME_RE = re.compile(r"^\s*addi_s\s+x32\s*,\s*x32\s*,\s*-(\d+)\s*$", re.MULTILINE)


def vector_spill_region(asm_text: str) -> Optional[Tuple[int, int]]:
    """``(low, top)`` byte range the compiled program can use for vector spills, or None.

    ``top`` is the x32 value loaded by ``main``'s prologue; ``low`` is ``top`` minus
    the sum of every function's vector frame (an upper bound on the depth: the
    kernels have no recursion).
    """
    m = _SPILL_LUI_RE.search(asm_text)
    if m is None:
        return None
    top = int(m.group(1)) << 7
    nxt = _SPILL_ADDI_RE.match(asm_text, m.end() + 1)
    if nxt is not None and int(nxt.group(1)) >= 0:
        top += int(nxt.group(1))
    depth = sum(int(x) for x in _SPILL_FRAME_RE.findall(asm_text))
    return top - depth, top


def check_vector_spill_band(asm_text: str, dram: Any, tag: str) -> None:
    """Refuse a DRAM image whose data lies where the program spills vectors."""
    if os.environ.get("ATALLA_ALLOW_SPILL_OVERLAP", "0") == "1":
        return
    region = vector_spill_region(asm_text)
    data = getattr(dram, "_bytes", None)
    if region is None or not data:
        return
    low, top = region
    if not (VEC_SPILL_LO <= low and top <= VEC_SPILL_HI):
        # The compiler moved or grew its spill area: the layout constants above are stale.
        band_lo, band_hi = min(low, top - (VEC_SPILL_TOP - VEC_SPILL_LO)), top
    else:
        band_lo, band_hi = VEC_SPILL_LO, VEC_SPILL_HI
    if max(data) < band_lo or min(data) >= band_hi:
        return
    hit = next((a for a in range(band_lo, band_hi) if a in data), None)
    if hit is not None:
        raise RuntimeError(
            f"{tag}: DRAM image has data at 0x{hit:X}, inside the compiler's vector-spill "
            f"band [0x{band_lo:X}, 0x{band_hi:X}) (x32 is initialised to {top} by main's "
            "prologue and spills grow down from it); the program would overwrite its own "
            "operands. Place buffers with codegen.c_emitter._place(), or shrink the layer. "
            "Set ATALLA_ALLOW_SPILL_OVERLAP=1 to bypass this check."
        )


def _gemm_pad_dim(d: int) -> int:
    """Rows/columns the tiled GEMM kernel actually touches for a logical extent ``d``.

    ``gemm_c`` uses one fixed SDMA shape per operand: ``min(TILE, d)`` rows or
    columns for every tile.  For ``d <= TILE`` that is exact.  For ``d > TILE`` the
    last tile is always a full ``TILE``, so the kernel reads and writes up to the
    next multiple of ``TILE``; the DRAM image must own (and zero) that tail.
    """
    d = max(int(d), 1)
    return d if d <= TILE else int(math.ceil(d / TILE) * TILE)


def _gemm_image(A: np.ndarray, w_kn: np.ndarray, M: int, N: int, K: int,
                c_init: Optional[np.ndarray] = None):
    """DRAM image for one tiled GEMM ``C[:M, :N] (+)= A @ W`` and its crop tuple.

    Layout (all BF16, row-major): ``A`` as ``(Mp, k_stride)``, ``W'`` as
    ``(Np, k_stride)`` (``W.T``), ``C`` as ``(Mp, Np)``, then one zero row ``Z``.
    ``Mp``/``Np`` are :func:`_gemm_pad_dim` of ``M``/``N`` and the kernel is
    generated for ``(Mp, Np, K)``.  The padding rows/columns are explicit zeros, so

    Operands are placed with :func:`_place`, so none of them overlaps the
    compiler's vector-spill band below DRAM address 2,000,000.

    * a partial last M tile multiplies zero activation rows and writes zeros into
      rows ``M..Mp-1`` of its own C allocation (before 2026-11-29 those rows were
      read from whatever followed ``A`` and stored over ``Z`` and beyond);
    * a partial last N tile loads zero weight rows ``N..Np-1`` and its C tile no
      longer wraps into the next output row (the C stride used to be ``N`` while
      the tile was ``TILE`` wide, and the weight rows past ``N`` were read from the
      C region once ``(Np - N) * k_stride * 2`` exceeded the 4 KiB alignment slack:
      the non-finite output at M=2, N=40, K=1024 and wrong values at larger K).

    For ``M`` and ``N`` each ``<= TILE`` or a multiple of ``TILE`` the image and the
    generated C are byte-identical to the previous layout; for the other shapes
    the instruction, packet and SDMA byte counts are unchanged (same tile grid),
    only addresses and the C stride move.

    Returns ``(img, C_GMEM, (Mp, Np, M, N))``.
    """
    Mp, Np = _gemm_pad_dim(M), _gemm_pad_dim(N)
    ks = _gemm_k_stride(K)
    A = np.asarray(A, dtype=np.float32)
    a_buf = np.zeros((Mp, ks), dtype=np.float32)
    a_buf[:M, :K] = A[:M, :K]
    w = np.asarray(w_kn, dtype=np.float32)
    if w.shape != (K, N):
        raise ValueError(f"GEMM weight must be (K, N) = ({K}, {N}), got {w.shape}")
    w_buf = np.zeros((Np, ks), dtype=np.float32)
    w_buf[:N, :K] = w.T
    c_buf = np.zeros((Mp, Np), dtype=np.float32)
    if c_init is not None:
        c_buf[:M, :N] = np.asarray(c_init, dtype=np.float32).reshape(M, N)

    # No operand may straddle the compiler's vector-spill band (see _place).
    A_GMEM = _place(0x1000, Mp * ks * 2)
    W_GMEM = _place(A_GMEM + _align_data(Mp * ks * 2), Np * ks * 2)
    C_GMEM = _place(W_GMEM + _align_data(Np * ks * 2), Mp * Np * 2 + TILE * 2)
    Z_GMEM = C_GMEM + Mp * Np * 2

    img = DRAMWriter()
    _write_gemm_params(img, A_GMEM, W_GMEM, C_GMEM, Mp, Np, K, Z_GMEM)
    _write_matrix(img, A_GMEM, a_buf, Mp, ks)
    _write_matrix(img, W_GMEM, w_buf, Np, ks)
    _write_matrix(img, C_GMEM, c_buf, Mp, Np)
    _write_zeros(img, Z_GMEM, TILE)
    return img, C_GMEM, (Mp, Np, M, N)


def crop_padded_result(flat: np.ndarray, crop: Tuple[int, int, int, int]) -> np.ndarray:
    """Logical ``(M, N)`` result from the raw ``(Mp, Np)`` C read-back."""
    Mp, Np, M, N = crop
    return np.ascontiguousarray(np.asarray(flat).reshape(Mp, Np)[:M, :N])


def _write_matrix(img: DRAMWriter, base_addr: int, mat: np.ndarray, rows: int, cols: int):
    flat = mat.flatten()
    for i in range(min(rows * cols, len(flat))):
        img.bf16(base_addr + i * 2, float(flat[i]))


def _write_gemm_rhs_weight(img: DRAMWriter, base_addr: int, w_kn: np.ndarray) -> None:
    """Pack RHS for tiled GEMM: logical ``C = A @ W`` with ``W`` shape ``(K, N)``.

    Stored as ``W.T`` row-major (``N`` × ``K``), each row zero-padded to
    ``_gemm_k_stride(K)`` so SDMA can fetch ``tile_n`` lanes when ``K < TILE``.
    Must stay consistent with the generated C kernel’s SDMA + ``lw.vi`` order and the
    column-stationary buffer contract in ``functional_sim`` / ``gemm.py``.
    """
    w = np.asarray(w_kn, dtype=np.float32)
    k, n = w.shape
    ks = _gemm_k_stride(k)
    buf = np.zeros((n, ks), dtype=np.float32)
    buf[:, :k] = w.T
    _write_matrix(img, base_addr, buf, n, ks)


def _write_zeros(img: DRAMWriter, base_addr: int, count: int):
    for i in range(count):
        img.bf16(base_addr + i * 2, 0.0)


def _gemm_map_metrics(M: int, N: int, K: int, *, kind: str = "gemm") -> Dict[str, Any]:
    """Tiled GEMM / conv-as-GEMM: logical M,N,K, tile counts, DRAM BF16 byte estimates."""
    ks = _gemm_k_stride(K)
    return {
        "map_kind": kind,
        "map_M": int(M),
        "map_N": int(N),
        "map_K": int(K),
        "map_TILE": int(TILE),
        "map_M_tiles": int(math.ceil(M / TILE)),
        "map_N_tiles": int(math.ceil(N / TILE)),
        "map_K_tiles": int(math.ceil(K / TILE)),
        "map_k_stride": int(ks),
        "bytes_est_activation": int(M * ks * 2),
        "bytes_est_weight": int(N * ks * 2),
        "bytes_est_output": int(M * N * 2),
        "bytes_est_Z_tile": int(TILE * 2),
        "map_reuse_note": (
            "A-tile sweeps N; W-tile sweeps M; K outer with accum in C (see tiled GEMM kernel)"
        ),
    }


# ---------------------------------------------------------------------------
# Top-level emitters
# ---------------------------------------------------------------------------

def emit_conv(node: Node, gm: GraphModule,
              input_data: np.ndarray, tc: TileConfig) -> LayerEmission:
    p = tc.params
    M, N, K = p["M"], p["N"], p["K"]
    R, S, C_in = p["R"], p["S"], p["C_in"]

    mod = _get_module(gm, node.target) if node.op == "call_module" else None
    bias_np: Optional[np.ndarray] = None
    if mod is not None:
        weight_np = _to_bf16_array(mod.weight)
        if getattr(mod, "bias", None) is not None:
            bias_np = _to_bf16_array(mod.bias).reshape(-1)
    else:
        weight_tensor = _constant_tensor(gm, node.args[1])
        if weight_tensor is None:
            raise NotImplementedError(
                f"{node.name}: convolution weight {node.args[1]} is not a constant graph attribute")
        weight_np = _to_bf16_array(weight_tensor)
        if len(node.args) >= 3 and isinstance(node.args[2], Node):
            bias_tensor = _constant_tensor(gm, node.args[2])
            if bias_tensor is not None:
                bias_np = _to_bf16_array(bias_tensor).reshape(-1)
    # PyTorch conv weights are OIHW; im2col emits each patch in (r, s, c) order,
    # so flatten weights in (r, s, c, out) to keep GEMM K aligned.
    weight_flat = weight_np.reshape(N, C_in, R, S).transpose(2, 3, 1, 0).reshape(K, N)

    H, W = p["H"], p["W"]
    total_expected = H * W * C_in
    flat = input_data.flatten()
    if len(flat) < total_expected:
        padded = np.zeros(total_expected, dtype=np.float32)
        padded[:len(flat)] = flat
        flat = padded
    else:
        flat = flat[:total_expected]
    if input_data.ndim == 4 and input_data.shape[1] == C_in:
        input_nhwc = input_data.transpose(0, 2, 3, 1)
    elif input_data.ndim == 4 and input_data.shape[3] == C_in:
        input_nhwc = input_data
    else:
        input_nhwc = flat.reshape(1, C_in, H, W).transpose(0, 2, 3, 1)
    A_mat = im2col(input_nhwc, 1, H, W, C_in, p["R"], p["S"], p["stride"], p["pad"])
    c_init = None
    if bias_np is not None and bias_np.size == N:
        c_init = np.tile(bias_np.reshape(1, N), (M, 1))
    img, C_GMEM, crop = _gemm_image(A_mat, weight_flat, M, N, K, c_init=c_init)

    out_shape = get_node_shape(node)
    em = LayerEmission()
    em.c_source = _gemm_c(crop[0], crop[1], K)
    em.dram = img
    em.output_addr = C_GMEM
    em.output_shape = out_shape if out_shape else (1, N, p["Ho"], p["Wo"])
    em.output_elements = crop[0] * crop[1]
    em.pad_crop = crop
    em.conv_post = {
        "Ho": p["Ho"],
        "Wo": p["Wo"],
        "C": N,
        "final_shape": em.output_shape,
    }
    em.layer_metrics = {
        **_gemm_map_metrics(M, N, K, kind="conv_as_gemm"),
        "map_R": int(R),
        "map_S": int(S),
        "map_C_in": int(C_in),
        "map_H": int(H),
        "map_W": int(W),
        "map_Ho": int(p["Ho"]),
        "map_Wo": int(p["Wo"]),
    }
    return em


def emit_linear(node: Node, gm: GraphModule,
                input_data: np.ndarray, tc: TileConfig) -> LayerEmission:
    p = tc.params
    M, N, K = p["M"], p["N"], p["K"]

    mod = _get_module(gm, node.target) if node.op == "call_module" else None
    if mod is not None:
        W_mat = _to_bf16_array(mod.weight).T
    else:
        weight_node = node.args[1]
        attr = gm
        for part in weight_node.target.split("."):
            attr = getattr(attr, part)
        weight_np = _to_bf16_array(attr)
        W_mat = weight_np.T if weight_np.shape[0] == N else weight_np

    A = np.asarray(input_data, dtype=np.float32).reshape(M, K)
    img, C_GMEM, crop = _gemm_image(A, np.asarray(W_mat, dtype=np.float32).reshape(K, N), M, N, K)
    A_GMEM = 0x1000

    out_shape = get_node_shape(node)
    em = LayerEmission()
    em.c_source = _gemm_c(crop[0], crop[1], K)
    em.dram = img
    em.output_addr = C_GMEM
    em.output_shape = out_shape if out_shape else (M, N)
    em.output_elements = crop[0] * crop[1]
    em.pad_crop = crop
    em.layer_metrics = _gemm_map_metrics(M, N, K, kind="gemm")
    if isinstance(node.args[0], Node):
        pr = node.args[0]
        in_plan = pr.meta.get("dram_addr", "?")
        in_plan_s = _fmt_plan_dram(in_plan) if isinstance(in_plan, int) else repr(in_plan)
        _emit_addr_debug(
            "linear/gemm",
            node,
            A_GMEM_input_buffer=f"0x{A_GMEM:x}",
            C_GMEM_output=f"0x{C_GMEM:x}",
            input_fx_name=pr.name,
            input_node_plan_dram=in_plan_s,
            note=(
                "A is filled from activation_cache; not wired to sdpa flash O(0x7000) in-image. "
                "0x5000 here is C_GMEM output for this matmul, not V buffer."
            ),
        )
    return em


def emit_relu(node: Node, input_data: np.ndarray, tc: TileConfig) -> LayerEmission:
    p = tc.params
    total = p["total_elements"]
    width = min(p["width"], 32)
    rows = _elementwise_rows(total, width)

    flat = input_data.flatten()[:total]
    nb = rows * width * 2
    IN_GMEM = _place(0x1000, nb)
    OUT_GMEM = _place(IN_GMEM + _align_data(nb), nb)

    img = DRAMWriter()
    img.u32(ADDR_TABLE + 0, IN_GMEM)
    img.u32(ADDR_TABLE + 4, OUT_GMEM)
    _write_runtime_params(img, kernel_config.elementwise_params(total, width, False))

    padded = np.zeros(rows * width, dtype=np.float32)
    padded[:len(flat)] = flat
    for i in range(rows * width):
        img.bf16(IN_GMEM + i * 2, float(padded[i]))

    input_shape = get_node_shape(node)
    out_shape = input_shape if input_shape else (total,)

    em = LayerEmission()
    em.c_source = _relu_c(total, width)
    em.dram = img
    em.output_addr = OUT_GMEM
    em.output_shape = out_shape
    em.output_elements = total
    em.layer_metrics = {
        "map_kind": "relu",
        "map_rows": int(rows),
        "map_width": int(width),
        "bytes_est_in": int(rows * width * 2),
        "bytes_est_out": int(rows * width * 2),
    }
    return em


def emit_threshold_backward(
    node: Node, activation_cache: Dict[str, np.ndarray], tc: TileConfig
) -> LayerEmission:
    p = tc.params
    out_shape = get_node_shape(node)
    total = int(p.get("total_elements", 0) or 0)
    if total <= 0 and out_shape:
        total = int(math.prod(out_shape))

    grad_arg = node.args[0] if len(node.args) > 0 else None
    x_arg = node.args[1] if len(node.args) > 1 else None

    grad_data = (
        activation_cache.get(grad_arg.name)
        if isinstance(grad_arg, Node)
        else (grad_arg if isinstance(grad_arg, np.ndarray) else None)
    )
    x_data = (
        activation_cache.get(x_arg.name)
        if isinstance(x_arg, Node)
        else (x_arg if isinstance(x_arg, np.ndarray) else None)
    )

    if grad_data is None and x_data is not None:
        grad_data = np.zeros_like(x_data)
    elif x_data is None and grad_data is not None:
        x_data = np.zeros_like(grad_data)
    elif grad_data is None and x_data is None:
        grad_data = np.zeros(total or 1, dtype=np.float32)
        x_data = np.zeros(total or 1, dtype=np.float32)

    grad_flat = np.asarray(grad_data, dtype=np.float32).ravel()
    x_flat = np.asarray(x_data, dtype=np.float32).ravel()

    if total <= 0:
        total = max(int(grad_flat.size), int(x_flat.size))

    out_shape_resolved = out_shape if out_shape else (total,)
    width = 32
    rows = math.ceil(total / width)
    sp_rows = min(rows, TILE)
    tile_count = math.ceil(rows / sp_rows)
    tile_bytes = sp_rows * width * 2

    sdma_sp0 = sdma_ctl_val(0, sp_rows, width, width)
    sdma_sp1 = sdma_ctl_val(1, sp_rows, width, width)

    GRAD_GMEM = 0x1000
    X_GMEM = GRAD_GMEM + _align_data(rows * width * 2)
    OUT_GMEM = X_GMEM + _align_data(rows * width * 2)

    img = DRAMWriter()
    img.u32(ADDR_TABLE + 0, GRAD_GMEM)
    img.u32(ADDR_TABLE + 4, X_GMEM)
    img.u32(ADDR_TABLE + 8, OUT_GMEM)
    img.u32(ADDR_TABLE + 12, tile_count)
    img.u32(ADDR_TABLE + 16, sp_rows)
    img.u32(ADDR_TABLE + 20, sdma_sp0)
    img.u32(ADDR_TABLE + 24, sdma_sp1)
    img.u32(ADDR_TABLE + 28, tile_bytes)

    padded_grad = np.zeros(rows * width, dtype=np.float32)
    padded_x = np.zeros(rows * width, dtype=np.float32)
    padded_grad[: min(len(grad_flat), rows * width)] = grad_flat[: rows * width]
    padded_x[: min(len(x_flat), rows * width)] = x_flat[: rows * width]

    for i in range(rows * width):
        img.bf16(GRAD_GMEM + i * 2, float(padded_grad[i]))
        img.bf16(X_GMEM + i * 2, float(padded_x[i]))

    em = LayerEmission()
    em.c_source = _threshold_backward_c(total, width)
    em.dram = img
    em.output_addr = OUT_GMEM
    em.output_shape = out_shape_resolved
    em.output_elements = total
    em.layer_metrics = {
        "map_kind": "threshold_backward",
        "map_rows": int(rows),
        "map_width": int(width),
        "bytes_est_in": int(rows * width * 4),
        "bytes_est_out": int(rows * width * 2),
    }
    return em


def emit_sum_dim(
    node: Node, input_data: np.ndarray, tc: TileConfig
) -> LayerEmission:
    p = tc.params
    out_shape = get_node_shape(node)
    num_rows = int(p.get("num_rows", 1))
    num_cols = int(p.get("num_cols", 32))
    if num_rows <= 0:
        num_rows = 1
    if num_cols <= 0:
        num_cols = 32

    width = min(num_cols, 32)
    col_tiles = math.ceil(num_cols / width)

    IN_GMEM = 0x1000
    OUT_GMEM = IN_GMEM + _align_data(num_rows * num_cols * 2)

    sdma_ctl_in = sdma_ctl_val(0, num_rows, width, num_cols)
    sdma_ctl_out = sdma_ctl_val(0, 1, width, num_cols)
    in_tile_bytes = width * 2
    out_tile_bytes = width * 2

    img = DRAMWriter()
    img.u32(ADDR_TABLE + 0, IN_GMEM)
    img.u32(ADDR_TABLE + 4, OUT_GMEM)
    img.u32(ADDR_TABLE + 8, num_rows)
    img.u32(ADDR_TABLE + 12, col_tiles)
    img.u32(ADDR_TABLE + 16, sdma_ctl_in)
    img.u32(ADDR_TABLE + 20, sdma_ctl_out)
    img.u32(ADDR_TABLE + 24, in_tile_bytes)
    img.u32(ADDR_TABLE + 28, out_tile_bytes)

    flat_in = np.asarray(input_data, dtype=np.float32).ravel()
    padded_in = np.zeros(num_rows * num_cols, dtype=np.float32)
    padded_in[: min(len(flat_in), len(padded_in))] = flat_in[: len(padded_in)]

    for i in range(num_rows * num_cols):
        img.bf16(IN_GMEM + i * 2, float(padded_in[i]))

    out_shape_resolved = out_shape if out_shape else (num_cols,)

    em = LayerEmission()
    em.c_source = _sum_dim_c(num_rows, num_cols)
    em.dram = img
    em.output_addr = OUT_GMEM
    em.output_shape = out_shape_resolved
    em.output_elements = num_cols
    em.layer_metrics = {
        "map_kind": "sum_dim",
        "map_rows": int(num_rows),
        "map_cols": int(num_cols),
        "bytes_est_in": int(num_rows * num_cols * 2),
        "bytes_est_out": int(num_cols * 2),
    }
    return em


def emit_mse_loss(
    node: Node, activation_cache: Dict[str, np.ndarray], tc: TileConfig
) -> LayerEmission:
    p = tc.params
    total = int(p.get("total_elements", 32))
    width = 32
    rows = math.ceil(total / width)
    sp_rows = min(rows, TILE)
    tile_count = math.ceil(rows / sp_rows)
    tile_bytes = sp_rows * width * 2
    scale = float(1.0 / max(total, 1))

    x_arg = node.args[0] if len(node.args) > 0 else None
    y_arg = node.args[1] if len(node.args) > 1 else None

    x_data = activation_cache.get(x_arg.name) if isinstance(x_arg, Node) else None
    y_data = activation_cache.get(y_arg.name) if isinstance(y_arg, Node) else None

    if x_data is None:
        x_data = np.zeros(total, dtype=np.float32)
    if y_data is None:
        y_data = np.zeros(total, dtype=np.float32)

    flat_x = np.asarray(x_data, dtype=np.float32).ravel()
    flat_y = np.asarray(y_data, dtype=np.float32).ravel()

    X_GMEM = 0x1000
    Y_GMEM = X_GMEM + _align_data(rows * width * 2)
    OUT_GMEM = Y_GMEM + _align_data(rows * width * 2)

    sdma_sp0 = sdma_ctl_val(0, sp_rows, width, width)
    sdma_sp1 = sdma_ctl_val(1, sp_rows, width, width)
    sdma_out = sdma_ctl_val(0, 1, 1, 1)

    img = DRAMWriter()
    img.u32(ADDR_TABLE + 0, X_GMEM)
    img.u32(ADDR_TABLE + 4, Y_GMEM)
    img.u32(ADDR_TABLE + 8, OUT_GMEM)
    img.u32(ADDR_TABLE + 12, tile_count)
    img.u32(ADDR_TABLE + 16, sp_rows)
    img.u32(ADDR_TABLE + 20, sdma_sp0)
    img.u32(ADDR_TABLE + 24, sdma_sp1)
    img.u32(ADDR_TABLE + 28, tile_bytes)
    img.f32(ADDR_TABLE + 32, scale)
    img.u32(ADDR_TABLE + 36, sdma_out)

    padded_x = np.zeros(rows * width, dtype=np.float32)
    padded_y = np.zeros(rows * width, dtype=np.float32)
    padded_x[: min(len(flat_x), len(padded_x))] = flat_x[: len(padded_x)]
    padded_y[: min(len(flat_y), len(padded_y))] = flat_y[: len(padded_y)]

    for i in range(rows * width):
        img.bf16(X_GMEM + i * 2, float(padded_x[i]))
        img.bf16(Y_GMEM + i * 2, float(padded_y[i]))

    em = LayerEmission()
    em.c_source = _mse_loss_c(total, width)
    em.dram = img
    em.output_addr = OUT_GMEM
    em.output_shape = ()
    em.output_elements = 1
    em.layer_metrics = {
        "map_kind": "mse_loss",
        "map_rows": int(rows),
        "map_width": int(width),
        "bytes_est_in": int(rows * width * 4),
        "bytes_est_out": 2,
    }
    return em


def emit_mse_loss_backward(
    node: Node, activation_cache: Dict[str, np.ndarray], tc: TileConfig
) -> LayerEmission:
    p = tc.params
    total = int(p.get("total_elements", 32))
    width = 32
    rows = math.ceil(total / width)
    sp_rows = min(rows, TILE)
    tile_count = math.ceil(rows / sp_rows)
    tile_bytes = sp_rows * width * 2
    scale = float(2.0 / max(total, 1))

    # PyTorch aten.mse_loss_backward signature: (grad_out, pred, target)
    if len(node.args) >= 3:
        x_arg = node.args[1]
        y_arg = node.args[2]
    elif len(node.args) == 2:
        x_arg = node.args[0]
        y_arg = node.args[1]
    else:
        x_arg, y_arg = None, None

    x_data = activation_cache.get(x_arg.name) if isinstance(x_arg, Node) else None
    y_data = activation_cache.get(y_arg.name) if isinstance(y_arg, Node) else None

    if x_data is None:
        x_data = np.zeros(total, dtype=np.float32)
    if y_data is None:
        y_data = np.zeros(total, dtype=np.float32)

    flat_x = np.asarray(x_data, dtype=np.float32).ravel()
    flat_y = np.asarray(y_data, dtype=np.float32).ravel()

    out_shape = get_node_shape(node) or (total,)

    X_GMEM = 0x1000
    Y_GMEM = X_GMEM + _align_data(rows * width * 2)
    OUT_GMEM = Y_GMEM + _align_data(rows * width * 2)

    sdma_sp0 = sdma_ctl_val(0, sp_rows, width, width)
    sdma_sp1 = sdma_ctl_val(1, sp_rows, width, width)

    img = DRAMWriter()
    img.u32(ADDR_TABLE + 0, X_GMEM)
    img.u32(ADDR_TABLE + 4, Y_GMEM)
    img.u32(ADDR_TABLE + 8, OUT_GMEM)
    img.u32(ADDR_TABLE + 12, tile_count)
    img.u32(ADDR_TABLE + 16, sp_rows)
    img.u32(ADDR_TABLE + 20, sdma_sp0)
    img.u32(ADDR_TABLE + 24, sdma_sp1)
    img.u32(ADDR_TABLE + 28, tile_bytes)
    img.f32(ADDR_TABLE + 32, scale)

    padded_x = np.zeros(rows * width, dtype=np.float32)
    padded_y = np.zeros(rows * width, dtype=np.float32)
    padded_x[: min(len(flat_x), len(padded_x))] = flat_x[: len(padded_x)]
    padded_y[: min(len(flat_y), len(padded_y))] = flat_y[: len(padded_y)]

    for i in range(rows * width):
        img.bf16(X_GMEM + i * 2, float(padded_x[i]))
        img.bf16(Y_GMEM + i * 2, float(padded_y[i]))

    em = LayerEmission()
    em.c_source = _mse_loss_backward_c(total, width)
    em.dram = img
    em.output_addr = OUT_GMEM
    em.output_shape = out_shape
    em.output_elements = total
    em.layer_metrics = {
        "map_kind": "mse_loss_backward",
        "map_rows": int(rows),
        "map_width": int(width),
        "bytes_est_in": int(rows * width * 4),
        "bytes_est_out": int(rows * width * 2),
    }
    return em


def emit_softmax(node: Node, input_data: np.ndarray, tc: TileConfig) -> LayerEmission:
    p = tc.params
    if "num_rows" in p:
        num_rows = int(p["num_rows"])
        row_len = int(p["row_len"])
        dim = int(p.get("softmax_dim", -1))
    else:
        num_rows, row_len, dim = 1, int(p.get("length", 1)), -1

    out_shape = get_node_shape(node)
    total = num_rows * row_len

    x = np.asarray(input_data, dtype=np.float32)
    perm = None
    if out_shape:
        x = x.reshape(out_shape)
        nd = x.ndim
        if dim < 0:
            dim += nd
        if 0 <= dim < nd - 1:
            perm = list(range(nd))
            perm[dim], perm[-1] = perm[-1], perm[dim]
            x = np.transpose(x, perm)
        mat = x.reshape(num_rows, row_len)
    else:
        mat = x.reshape(num_rows, row_len)

    flat_rows = mat.reshape(-1)
    if flat_rows.size != total:
        raise ValueError(
            f"softmax layout mismatch: got {flat_rows.size} elems, expect {total}"
        )

    wide_non_last = bool(out_shape) and row_len > 32 and dim != x.ndim - 1
    if row_len > SOFTMAX_WIDE_MAX_ROW or wide_non_last:
        # A row must fit one 32-row scratchpad tile (row_len <= 1024); wide rows on
        # a non-last axis are not laid out by this emitter.
        em = LayerEmission()
        em.skip_emulator = True
        os = tuple(out_shape) if out_shape else (num_rows, row_len)
        xt = torch.from_numpy(np.asarray(input_data, dtype=np.float32).reshape(os))
        d = int(p.get("softmax_dim", -1))
        y = torch.nn.functional.softmax(xt, dim=d).numpy()
        em.numpy_result = y
        em.output_shape = os
        em.output_elements = int(y.size)
        em.dram = DRAMWriter()
        return em

    # In-place buffer; rows wider than 32 are padded to a multiple of 32 in DRAM.
    row_stride = _softmax_wide_vectors(row_len) * TILE if row_len > 32 else row_len
    IN_GMEM = _place(0x1000, num_rows * row_stride * 2)
    img = DRAMWriter()
    img.u32(ADDR_TABLE + 0, IN_GMEM)
    img.u32(ADDR_TABLE + 4, 0)
    _write_runtime_params(img, kernel_config.softmax_params(num_rows, row_len))

    em = LayerEmission()
    if row_len > 32:
        # Wide rows: nv vectors per row, each row padded to nv * 32 in DRAM.
        nv = _softmax_wide_vectors(row_len)
        stride = nv * TILE
        padded = np.full((num_rows, stride), SOFTMAX_PAD_VALUE, dtype=np.float32)
        padded[:, :row_len] = mat
        _write_matrix(img, IN_GMEM, padded, num_rows, stride)
        em.c_source = _softmax_c_rows_wide(num_rows, row_len)
        em.output_elements = num_rows * stride
        em.pad_crop = (num_rows, stride, num_rows, row_len)
    else:
        for i in range(total):
            img.bf16(IN_GMEM + i * 2, float(flat_rows[i]))
        em.c_source = _softmax_c_batched(num_rows, row_len)
        em.output_elements = total
    em.dram = img
    em.output_addr = IN_GMEM
    em.output_shape = tuple(out_shape) if out_shape else (num_rows, row_len)
    if perm is not None:
        em.softmax_post = {
            "packed_shape": tuple(x.shape),
            "inverse_axes": tuple(int(i) for i in np.argsort(perm)),
        }
    em.layer_metrics = {
        "map_kind": "softmax",
        "map_num_rows": int(num_rows),
        "map_row_len": int(row_len),
        "map_row_vectors": int(_softmax_wide_vectors(row_len)),
        "bytes_est_io_inplace": int(total * 2),
    }
    return em


def emit_matmul(node: Node, gm: GraphModule,
                input_data: np.ndarray,
                activation_cache: Dict[str, np.ndarray],
                tc: TileConfig) -> LayerEmission:
    p = tc.params
    M, N, K = p["M"], p["N"], p["K"]

    rhs_node = node.args[1]
    if isinstance(rhs_node, Node) and rhs_node.name in activation_cache:
        W_mat = activation_cache[rhs_node.name]
    else:
        # Direct matmul(x, W): W is (K, N) in memory (e.g. ParameterList).  Lowered
        # Linear uses matmul(x, W.T) so rhs is a transpose node — use activation_cache.
        attr = gm
        for part in rhs_node.target.split("."):
            attr = getattr(attr, part)
        W_mat = _to_bf16_array(attr)

    A = input_data.reshape(-1, K)[:M, :]
    W_mat = np.asarray(W_mat, dtype=np.float32)
    # RHS must be logical (K, N) for C = A @ W. nn.Linear stores (N, K); lower_linear_modules
    # uses matmul(x, weight.transpose(-1,-2)), so the transpose node's value is already (K, N).
    # For square (K,K), (N,K) and (K,N) shapes collide — do not double-transpose that case.
    rhs_tr = (
        isinstance(rhs_node, Node)
        and rhs_node.op == "call_method"
        and rhs_node.target == "transpose"
    )
    if W_mat.shape == (K, N):
        pass
    elif W_mat.shape == (N, K) and N != K:
        W_mat = W_mat.T
    elif W_mat.shape == (N, K) and N == K:
        if not rhs_tr:
            W_mat = W_mat.T
    elif W_mat.size == K * N:
        W_mat = W_mat.reshape(K, N)
    else:
        W_mat = W_mat.T
    img, C_GMEM, crop = _gemm_image(A, W_mat, M, N, K)

    out_shape = get_node_shape(node)
    em = LayerEmission()
    em.c_source = _gemm_c(crop[0], crop[1], K)
    em.dram = img
    em.output_addr = C_GMEM
    em.output_shape = tuple(out_shape) if out_shape else ((M, N) if M > 1 else (N,))
    em.output_elements = crop[0] * crop[1]
    em.pad_crop = crop
    em.layer_metrics = _gemm_map_metrics(M, N, K, kind="gemm")
    return em


def _emit_maxpool_pooling(node: Node, input_data: np.ndarray, tc: TileConfig) -> LayerEmission:
    """Graph MaxPool2d through ``kernels/pooling_nchw_max.c`` (``ATALLA_KERNEL_SOURCE=runtime``).

    Batch, padding, dilation and ceil mode are supported and the whole window is
    reduced on the simulator, so there is no ``maxpool_post`` and no width limit.
    """
    # Import lazily: the standalone emitter shares LayerEmission/DRAMWriter here.
    from codegen.pooling import emit_pooling
    from graph.layout import TensorView
    from graph.pooling import PoolingOp
    from graph.tile_planner import _pool_pair

    p = tc.params
    H, W, C = p["H"], p["W"], p["channels"]
    kernel, steps = _pool_pair(p["pool"]), _pool_pair(p["stride"])
    padding = _pool_pair(p.get("padding", 0))
    dilation = _pool_pair(p.get("dilation", 1))
    H_out, W_out = p["H_out"], p["W_out"]
    out_shape = get_node_shape(node)
    N = p.get("batch", out_shape[0] if out_shape and len(out_shape) == 4 else 1)
    shape = (N, C, H, W)
    final_shape = (N, C, H_out, W_out)
    if out_shape is not None:
        normalized = (1, *out_shape) if len(out_shape) == 3 else tuple(out_shape)
        if normalized != final_shape:
            raise ValueError("MaxPool2d planned output disagrees with graph shape")
    data = np.asarray(input_data, dtype=np.float32)
    if data.size != N * C * H * W:
        raise ValueError("MaxPool2d execution input disagrees with planned shape")
    data = data.reshape(shape)

    # Packing/fill only: all window comparisons execute in pooling_nchw_max.c.
    # Ceil mode may need additional trailing padding beyond symmetric PyTorch pad.
    padded_shape = tuple(max(size + 2 * pad, (out - 1) * step + (k - 1) * dil + 1)
                         for size, pad, out, step, k, dil in zip(
                             (H, W), padding, (H_out, W_out), steps, kernel, dilation))
    padded = np.pad(data, ((0, 0), (0, 0),
                          (padding[0], padded_shape[0] - H - padding[0]),
                          (padding[1], padded_shape[1] - W - padding[1])),
                    mode="constant", constant_values=-np.inf)
    source = (torch.from_numpy(padded.copy()).bfloat16().view(torch.int16)
              .numpy().astype('<i2').tobytes())
    elements = N * C * H_out * W_out
    op = PoolingOp('pooling_nchw_max', TensorView('input', padded.shape, 'bf16'),
                   TensorView('output', final_shape, 'bf16'), kernel,
                   strides=steps, dilations=dilation)
    em = emit_pooling(op, {'input': source, 'output': b'\x80\xff' * elements}).emission
    em.output_shape = tuple(out_shape) if out_shape is not None else final_shape
    em.layer_metrics.update({
        "map_kind": "maxpool", "map_N": N, "map_C": C, "map_H": H, "map_W": W,
        "map_pool": kernel, "map_stride": steps, "map_padding": padding,
        "map_dilation": dilation, "map_ceil_mode": p.get("ceil_mode", False),
        "bytes_est_in": len(source), "bytes_est_out_raw": elements * 2,
    })
    return em


def _emit_maxpool_tiled(node: Node, input_data: np.ndarray, tc: TileConfig) -> LayerEmission:
    """Tiled per-channel maxpool from ``kernels/maxpool.py`` (default, generated source).

    Vertical max on the simulator, horizontal reduction in ``run_graph`` via
    ``maxpool_post``; ``pool > 32`` uses the NumPy fallback (``use_numpy``).
    """
    p = tc.params
    H, W, C = p["H"], p["W"], p["channels"]
    pool, stride = p["pool"], p["stride"]
    H_out, W_out = p["H_out"], p["W_out"]

    total = H * W * C
    flat = input_data.flatten()
    if len(flat) < total:
        padded = np.zeros(total, dtype=np.float32)
        padded[:len(flat)] = flat
        flat = padded

    out_shape = get_node_shape(node) or (1, C, H_out, W_out)
    out_elems = C * H_out * W_out

    if p.get("use_numpy"):
        em = LayerEmission()
        em.skip_emulator = True
        data_nchw = flat[:total].reshape(1, C, H, W)
        out = np.full((1, C, H_out, W_out), -np.inf, dtype=np.float32)
        for c in range(C):
            for oh in range(H_out):
                for ow in range(W_out):
                    for pr in range(pool):
                        for pc_i in range(pool):
                            ih, iw = oh * stride + pr, ow * stride + pc_i
                            if ih < H and iw < W:
                                out[0, c, oh, ow] = max(out[0, c, oh, ow],
                                                         float(data_nchw[0, c, ih, iw]))
        em.numpy_result = out.reshape(out_shape)
        em.output_shape = out_shape
        em.output_elements = out_elems
        return em

    # Kernel writes per-output-row vectors of width W (vertical max per column);
    # horizontal max over the pool window is applied in run_graph (maxpool_post).
    channel_in_bytes = H * W * 2
    total_in_bytes = C * channel_in_bytes
    total_raw_out = C * H_out * W
    IN_GMEM = _place(0x1000, total_in_bytes)
    OUT_GMEM = _place(IN_GMEM + _align_data(total_in_bytes), total_raw_out * 2)

    img = DRAMWriter()
    img.u32(ADDR_TABLE + 0, IN_GMEM)
    img.u32(ADDR_TABLE + 4, OUT_GMEM)

    data_nchw = flat[:total].reshape(C, H, W) if C > 0 else flat[:total].reshape(1, H, W)
    for c in range(C):
        base = IN_GMEM + c * channel_in_bytes
        for r in range(H):
            for col in range(W):
                img.bf16(base + (r * W + col) * 2, float(data_nchw[c, r, col]))

    _write_zeros(img, OUT_GMEM, total_raw_out)

    em = LayerEmission()
    em.c_source = _maxpool_c(H, W, C, pool, stride)
    em.dram = img
    em.output_addr = OUT_GMEM
    em.output_elements = total_raw_out
    em.output_shape = (C, H_out, W)
    em.maxpool_post = dict(C=C, H_out=H_out, W=W, W_out=W_out,
                           pool=pool, stride=stride, final_shape=out_shape)
    tiling = _maxpool_tiling(H, W, pool, stride)
    em.layer_metrics = {
        "map_kind": "maxpool",
        "maxpool_tiles_per_channel": int(tiling["tiles_per_channel"]),
        "map_C": int(C),
        "map_H": int(H),
        "map_W": int(W),
        "map_pool": int(pool),
        "map_stride": int(stride),
        "bytes_est_in": int(C * H * W * 2),
        "bytes_est_out_raw": int(C * H_out * W * 2),
    }
    return em


def emit_maxpool(node: Node, input_data: np.ndarray, tc: TileConfig) -> LayerEmission:
    """MaxPool2d: generated tiled kernel by default, pooling_nchw_max.c in runtime mode."""
    if _runtime_kernels():
        return _emit_maxpool_pooling(node, input_data, tc)
    return _emit_maxpool_tiled(node, input_data, tc)


def emit_mul(
    node: Node, activation_cache: Dict[str, np.ndarray], tc: TileConfig
) -> LayerEmission:
    p = tc.params
    total = int(p.get("total_elements", 1))
    width = min(total, TILE)

    lhs_arg = node.args[0]
    rhs_arg = node.args[1]

    if isinstance(lhs_arg, Node) and lhs_arg.name in activation_cache:
        lhs = activation_cache[lhs_arg.name]
    elif isinstance(lhs_arg, (int, float)):
        lhs = np.array([lhs_arg], dtype=np.float32)
    else:
        lhs = np.ones(1, dtype=np.float32)

    if isinstance(rhs_arg, Node) and rhs_arg.name in activation_cache:
        rhs = activation_cache[rhs_arg.name]
    elif isinstance(rhs_arg, (int, float)):
        rhs = np.array([rhs_arg], dtype=np.float32)
    else:
        rhs = np.ones(1, dtype=np.float32)

    a_flat = lhs.flatten()
    b_flat = rhs.flatten()
    if len(b_flat) < len(a_flat):
        b_flat = np.resize(b_flat, a_flat.shape)
    elif len(a_flat) < len(b_flat):
        a_flat = np.resize(a_flat, b_flat.shape)
    a_flat = a_flat[:total]
    b_flat = b_flat[:total]

    rows = _elementwise_rows(total, width)
    nb = rows * width * 2
    A_GMEM = _place(0x1000, nb)
    B_GMEM = _place(A_GMEM + _align_data(nb), nb)
    C_GMEM = _place(B_GMEM + _align_data(nb), nb)

    img = DRAMWriter()
    img.u32(ADDR_TABLE + 0, A_GMEM)
    img.u32(ADDR_TABLE + 4, B_GMEM)
    img.u32(ADDR_TABLE + 8, C_GMEM)
    _write_runtime_params(img, kernel_config.elementwise_params(total, width, True))

    padded_a = np.zeros(rows * width, dtype=np.float32)
    padded_b = np.zeros(rows * width, dtype=np.float32)
    padded_a[: len(a_flat)] = a_flat
    padded_b[: len(b_flat)] = b_flat
    for i in range(rows * width):
        img.bf16(A_GMEM + i * 2, float(padded_a[i]))
        img.bf16(B_GMEM + i * 2, float(padded_b[i]))

    out_shape = get_node_shape(node)
    os2 = out_shape if out_shape else (total,)

    em = LayerEmission()
    em.c_source = _mul_c(total, width)
    em.dram = img
    em.output_addr = C_GMEM
    em.output_shape = os2
    em.output_elements = total
    em.layer_metrics = {
        "map_kind": "mul",
        "map_rows": int(rows),
        "map_width": int(width),
        "bytes_est_a": int(rows * width * 2),
        "bytes_est_b": int(rows * width * 2),
        "bytes_est_out": int(rows * width * 2),
    }
    return em


def emit_sdpa(
    node: Node,
    gm: GraphModule,
    activation_cache: Dict[str, np.ndarray],
    tc: TileConfig,
) -> LayerEmission:
    """Fused attention: hardware image when N=D=32, B=1; else BF16 reference."""
    p = tc.params
    b = int(p.get("B", 1))
    n = int(p.get("N", 1))
    d = int(p.get("D", 1))
    use_flash = bool(p.get("use_flash", False))
    inv = float(p.get("inv_sqrt_d", 1.0 / (d ** 0.5)))

    if len(node.args) < 3:
        em = LayerEmission()
        em.skip_emulator = True
        em.numpy_result = np.zeros((b, n, d), dtype=np.float32)
        em.output_shape = (b, n, d)
        em.output_elements = b * n * d
        return em

    qn, kn, vn = node.args[0], node.args[1], node.args[2]
    if not (
        isinstance(qn, Node)
        and isinstance(kn, Node)
        and isinstance(vn, Node)
        and qn.name in activation_cache
        and kn.name in activation_cache
        and vn.name in activation_cache
    ):
        em = LayerEmission()
        em.skip_emulator = True
        em.numpy_result = np.zeros((b, n, d), dtype=np.float32)
        em.output_shape = (b, n, d)
        em.output_elements = b * n * d
        return em

    qf = np.asarray(activation_cache[qn.name], dtype=np.float32).reshape(b, n, d)
    kf = np.asarray(activation_cache[kn.name], dtype=np.float32).reshape(b, n, d)
    vf = np.asarray(activation_cache[vn.name], dtype=np.float32).reshape(b, n, d)

    tq = torch.from_numpy(qf).to(torch.bfloat16)
    tk = torch.from_numpy(kf).to(torch.bfloat16)
    tv = torch.from_numpy(vf).to(torch.bfloat16)
    s = (tq @ tk.transpose(-2, -1)) * inv
    pr = torch.nn.functional.softmax(s.float(), dim=-1)
    ref = (pr @ tv.float()).numpy()

    if not use_flash or b != 1:
        em = LayerEmission()
        em.skip_emulator = True
        em.numpy_result = ref
        em.output_shape = (b, n, d)
        em.output_elements = b * n * d
        em.layer_metrics = {
            "map_kind": "atalla_sdpa",
            "map_B": b,
            "map_N": n,
            "map_D": d,
            "use_flash": False,
        }
        _emit_addr_debug(
            "sdpa(numpy ref)",
            node,
            output_gmem="(no kernel image; skip_emulator)",
            readback_addr="(n/a)",
        )
        return em

    c_path = Path(__file__).resolve().parent.parent / "kernels" / "flash_sdpa_n32d32.c"
    c_source = c_path.read_text()
    scale_addr = 0x0C00
    q_addr, k_addr, v_addr, o_addr = 0x1000, 0x3000, 0x5000, 0x7000
    img = DRAMWriter()
    img.f32(scale_addr, inv)
    # Systolic weight contract (functional_sim gemm.vv): each lw.vi'd vector w_c becomes
    # weight column c and gemm computes out[j] = sum_k a[k] * G[k, j] = sum_k a[k] * w_j[k],
    # i.e. lane j of the output is (activation . w_j).  The kernel loads tile row c as w_c
    # (reversed + shift mode, so DRAM row c -> column c).  Hence:
    #   scores: s[j] = q . K[j, :]  -> K tile row-major (w_j = K row j)      (K at 0x3000)
    #   P @ V : o[j] = p . V[:, j]  -> V tile must be V^T  (w_j = V column j) (V at 0x5000)
    # Storing V row-major made the kernel compute P @ V^T (docs/flash_sdpa_investigation.md).
    for i, val in enumerate(qf[0].reshape(-1)):
        img.bf16(q_addr + i * 2, float(val))
    for i, val in enumerate(kf[0].reshape(-1)):
        img.bf16(k_addr + i * 2, float(val))
    for i, val in enumerate(np.ascontiguousarray(vf[0].T).reshape(-1)):
        img.bf16(v_addr + i * 2, float(val))
    for i in range(n * d):
        img.bf16(o_addr + i * 2, 0.0)

    em = LayerEmission()
    em.c_source = c_source
    em.dram = img
    em.output_addr = o_addr
    em.output_shape = (1, n, d)
    em.output_elements = n * d
    nelem = n * d
    em.layer_metrics = {
        "map_kind": "atalla_sdpa",
        "map_B": 1,
        "map_N": n,
        "map_D": d,
        "use_flash": True,
        "bytes_est_in": int(3 * nelem * 2 + 4),
        "bytes_est_out": int(nelem * 2),
    }
    _emit_addr_debug(
        "sdpa(flash C)",
        node,
        Q_GMEM=f"0x{q_addr:x}",
        K_GMEM=f"0x{k_addr:x}",
        V_GMEM=f"0x{v_addr:x}",
        output_O_GMEM=f"0x{o_addr:x}",
        note="run_validate readback uses output_O_GMEM; next op repacks from activation_cache",
    )
    return em


def emit_add(node: Node, activation_cache: Dict[str, np.ndarray],
             tc: TileConfig) -> LayerEmission:
    """Elementwise add. Element count must follow the **output** tensor (see ``_plan_add``), not
    ``max(lhs.size, rhs.size)`` — the latter can stay at ``n_tokens * D`` when the FFN widens D."""
    p = tc.params
    out_shape = get_node_shape(node)
    n_elem = int(p.get("total_elements", 0) or 0)
    if n_elem <= 0 and out_shape:
        n_elem = int(math.prod(out_shape))
    lhs = activation_cache.get(node.args[0].name) if isinstance(node.args[0], Node) else None
    rhs_arg = node.args[1]
    if isinstance(rhs_arg, Node) and rhs_arg.name in activation_cache:
        rhs = activation_cache[rhs_arg.name]
    elif isinstance(rhs_arg, (int, float)):
        rhs = np.full_like(lhs, rhs_arg) if lhs is not None else np.array([rhs_arg])
    else:
        rhs = np.zeros_like(lhs) if lhs is not None else np.zeros(1)

    if lhs is None:
        lhs = np.zeros_like(rhs)

    a = np.asarray(lhs, dtype=np.float32)
    b = np.asarray(rhs, dtype=np.float32)
    # (2048,) flat from upstream matmul must be (1, 32, 64) before broadcasting with
    # a (64,) bias — otherwise (2048,) and (64,) are not broadcastable and we take a
    # fragile ``np.resize`` path.
    if out_shape and n_elem and int(n_elem) == int(math.prod(out_shape)):
        sh = tuple(int(d) for d in out_shape)
        if a.size == n_elem and a.shape != sh:
            a = a.reshape(sh)
        if b.size == n_elem and b.shape != sh:
            b = b.reshape(sh)
    try:
        a, b = np.broadcast_arrays(a, b)
    except ValueError:
        a_flat = a.ravel()
        b_flat = b.ravel()
        if len(b_flat) < len(a_flat):
            b_flat = np.resize(b_flat, a_flat.shape)
        elif len(a_flat) < len(b_flat):
            a_flat = np.resize(a_flat, b_flat.shape)
    else:
        a_flat = a.ravel()
        b_flat = b.ravel()

    if n_elem <= 0:
        n_elem = max(int(a_flat.size), int(b_flat.size))
    # Align to graph output size (e.g. 1×32×64) even if cache arrays were the wrong length.
    if a_flat.size < n_elem:
        t = np.zeros(n_elem, dtype=np.float32)
        t[: a_flat.size] = a_flat
        a_flat = t
    else:
        a_flat = a_flat[:n_elem]
    if b_flat.size < n_elem:
        t = np.zeros(n_elem, dtype=np.float32)
        t[: b_flat.size] = b_flat
        b_flat = t
    else:
        b_flat = b_flat[:n_elem]

    total = n_elem
    out_shape_resolved = out_shape if out_shape else (total,)
    if p.get("use_numpy"):
        em = LayerEmission()
        em.skip_emulator = True
        r = (a_flat + b_flat).astype(np.float32, copy=False)
        em.numpy_result = r.reshape(out_shape_resolved)
        em.output_shape = tuple(int(d) for d in out_shape_resolved)
        em.output_elements = int(r.size)
        em.layer_metrics = {
            "map_kind": "add",
            "map_rows": 0,
            "map_width": 0,
            "use_numpy": True,
            "bytes_est_a": int(total * 2),
            "bytes_est_b": int(total * 2),
            "bytes_est_out": int(total * 2),
        }
        return em

    width = min(total, 32)
    rows = _elementwise_rows(total, width)

    nb = rows * width * 2
    A_GMEM = _place(0x1000, nb)
    B_GMEM = _place(A_GMEM + _align_data(nb), nb)
    C_GMEM = _place(B_GMEM + _align_data(nb), nb)

    img = DRAMWriter()
    img.u32(ADDR_TABLE + 0, A_GMEM)
    img.u32(ADDR_TABLE + 4, B_GMEM)
    img.u32(ADDR_TABLE + 8, C_GMEM)
    _write_runtime_params(img, kernel_config.elementwise_params(total, width, True))

    padded_a = np.zeros(rows * width, dtype=np.float32)
    padded_b = np.zeros(rows * width, dtype=np.float32)
    padded_a[: len(a_flat)] = a_flat
    padded_b[: len(b_flat)] = b_flat
    for i in range(rows * width):
        img.bf16(A_GMEM + i * 2, float(padded_a[i]))
        img.bf16(B_GMEM + i * 2, float(padded_b[i]))

    em = LayerEmission()
    em.c_source = _add_c(total, width)
    em.dram = img
    em.output_addr = C_GMEM
    em.output_shape = out_shape_resolved
    em.output_elements = total
    em.layer_metrics = {
        "map_kind": "add",
        "map_rows": int(rows),
        "map_width": int(width),
        "bytes_est_a": int(rows * width * 2),
        "bytes_est_b": int(rows * width * 2),
        "bytes_est_out": int(rows * width * 2),
    }
    return em


def emit_layernorm(
    node: Node,
    gm: GraphModule,
    input_data: np.ndarray,
    activation_cache: Dict[str, np.ndarray],
    tc: TileConfig,
) -> LayerEmission:
    """LayerNorm: AtallaC when ``D % 32 == 0``, else PyTorch BF16 reference."""
    p = tc.params
    M, D = int(p["M"]), int(p["D"])
    eps = float(p["eps"])
    need = M * D
    flat = np.asarray(input_data, dtype=np.float32).flatten()
    if flat.size < need:
        pad = np.zeros(need, dtype=np.float32)
        pad[: flat.size] = flat
        flat = pad
    else:
        flat = flat[:need].copy()

    w_arr = np.ones(D, dtype=np.float32)
    b_arr = np.zeros(D, dtype=np.float32)
    if node.op == "call_module":
        mod = _get_module(gm, node.target)
        if getattr(mod, "elementwise_affine", True):
            w_arr = mod.weight.detach().float().cpu().numpy().astype(np.float32).flatten()[:D]
            if mod.bias is not None:
                b_arr = mod.bias.detach().float().cpu().numpy().astype(np.float32).flatten()[:D]
    else:
        if len(node.args) > 2 and node.args[2] is not None:
            wn = node.args[2]
            if isinstance(wn, Node) and wn.name in activation_cache:
                w_arr = np.asarray(activation_cache[wn.name], dtype=np.float32).flatten()[:D]
        if len(node.args) > 3 and node.args[3] is not None:
            bn = node.args[3]
            if isinstance(bn, Node) and bn.name in activation_cache:
                b_arr = np.asarray(activation_cache[bn.name], dtype=np.float32).flatten()[:D]

    out_shape = get_node_shape(node)
    os = tuple(out_shape) if out_shape else (M, D)

    use_hw = (D % 32 == 0) and D >= 32
    if use_hw:
        nb = M * D * 2
        IN0 = _place(0x1000, nb)
        OUT0 = _place(IN0 + _align_data(nb), nb)
        GM = _place(OUT0 + _align_data(nb), D * 2)
        BM = _place(GM + _align_data(D * 2), D * 2)

        img = DRAMWriter()
        img.u32(ADDR_TABLE + 0, IN0)
        img.u32(ADDR_TABLE + 4, OUT0)
        img.u32(ADDR_TABLE + 8, GM)
        img.u32(ADDR_TABLE + 12, BM)
        img.u32(ADDR_TABLE + 16, M & 0xFFFFFFFF)
        _write_runtime_params(img, kernel_config.layernorm_params(D, eps))

        for i in range(M * D):
            img.bf16(IN0 + i * 2, float(flat[i]))
        for i in range(D):
            img.bf16(GM + i * 2, float(w_arr[i]))
            img.bf16(BM + i * 2, float(b_arr[i]))

        em = LayerEmission()
        em.c_source = _layernorm_c(M, D, eps)
        em.dram = img
        em.output_addr = OUT0
        em.output_shape = os
        em.output_elements = need
        em.skip_emulator = False
        em.layer_metrics = {
            "map_kind": "layernorm",
            "map_M_rows": int(M),
            "map_D": int(D),
            "bytes_est_input": int(M * D * 2),
            "bytes_est_output": int(M * D * 2),
            "bytes_est_gamma": int(D * 2),
            "bytes_est_beta": int(D * 2),
        }
        return em

    x = torch.from_numpy(flat.reshape(M, D)).to(torch.bfloat16)
    wt = torch.from_numpy(w_arr.copy()).to(torch.bfloat16)
    bi = torch.from_numpy(b_arr.copy()).to(torch.bfloat16)
    y = torch.nn.functional.layer_norm(x, (D,), wt, bi, eps).float().numpy()

    em = LayerEmission()
    em.skip_emulator = True
    em.numpy_result = y.reshape(os)
    em.output_shape = os
    em.output_elements = int(y.size)
    em.dram = DRAMWriter()
    return em


def _f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


# Polynomial coefficients mirror tests/kernels/test_gelu.py (Aman's standalone suite).
_GELU_HORNER_WORDS = [0.001803, -0.037653, 0.360243, 0.008555, 0.5, 3.0, -3.0]
_GELU_TANH_WORDS = [
    0.797885, 0.035677, -0.002561, 0.039209, -0.237744, 0.968467, 1.0, -1.0, 0.5, 2.5, -2.5,
]


def gelu_kernel_method() -> str:
    """``ATALLA_GELU_KERNEL`` selects the GELU path in validate.

    "" / "0" / "torch" (default) -> PyTorch BF16 reference (NumPy fallback, no emulator).
    "horner" -> kernels/gelu.c   (6th-degree minimax polynomial, ~0.018 max abs err)
    "tanh"   -> kernels/gelu_tanh.c (tanh 7th-degree expansion, ~0.016 max abs err)
    "piecewise" -> kernels/gelu_piecewise.c (centered cubic segments, runtime coefficients)

    Unset with ``ATALLA_KERNEL_SOURCE=runtime`` -> "piecewise" (GELU always on the emulator).
    """
    v = os.environ.get("ATALLA_GELU_KERNEL", "").strip().lower()
    if v == "" and _runtime_kernels():
        return "piecewise"
    if v in ("", "0", "torch", "numpy", "off"):
        return "torch"
    if v in ("1", "horner"):
        return "horner"
    if v in ("tanh", "piecewise"):
        return v
    raise ValueError(f"ATALLA_GELU_KERNEL={v!r}: expected '', 'horner', 'tanh' or 'piecewise'")


def _emit_gelu_piecewise(node: Node, input_data: np.ndarray, tc: TileConfig) -> LayerEmission:
    """Vector GELU from ``kernels/gelu_piecewise.c`` (method ``piecewise``): host work only
    packs data and runtime coefficients."""
    total = int(tc.params["total_elements"])
    approximate = tc.params.get("approximate", "none")
    if approximate not in ("none", "tanh"):
        raise ValueError("GELU approximate must be none or tanh")
    flat = np.asarray(input_data, dtype=np.float32).ravel()
    if flat.size != total:
        raise ValueError("GELU execution input disagrees with planned shape")
    rows = max(1, math.ceil(total / 32))
    sp_rows = min(rows, 32)
    tile_count = math.ceil(rows / sp_rows)
    padded_count = tile_count * sp_rows * 32
    input_addr = 0x1000
    output_addr = input_addr + _align_data(padded_count * 2)
    img = DRAMWriter()
    values = [input_addr, output_addr, tile_count, sp_rows,
              sdma_ctl_val(0, sp_rows, 32, 32), sp_rows * 64]
    for i, value in enumerate(values):
        img.u32(ADDR_TABLE + i * 4, value)
    zero_addr = output_addr + padded_count * 2
    img.u32(ADDR_TABLE + 24, zero_addr)
    img.u32(ADDR_TABLE + 28, int(approximate == "tanh"))
    for offset, value in [(32, 0.), (36, 1.), (40, -1.), (44, float('inf'))]:
        img.f32(ADDR_TABLE + offset, value)
    for segment, c in enumerate(kernel_config.GELU_PIECEWISE_COEFFICIENTS[approximate]):
        values = [float(segment), float(segment + 1), segment + .5, *reversed(c)]
        for j, value in enumerate(values):
            img.f32(ADDR_TABLE + 48 + segment * 28 + j * 4, value)
    img.f32(ADDR_TABLE + 160, .5)
    img.write_zeros(zero_addr, 64)
    padded = np.zeros(padded_count, dtype=np.float32)
    padded[:total] = flat
    bits = torch.from_numpy(padded).bfloat16().view(torch.int16).numpy().astype('<i2')
    img.write_bytes(input_addr, bits.tobytes())
    img.write_zeros(output_addr, padded_count * 2)
    em = LayerEmission()
    em.c_source = _ek.gelu_c(method="piecewise")
    em.dram = img
    em.output_addr = output_addr
    shape = get_node_shape(node)
    em.output_shape = tuple(shape) if shape is not None else (total,)
    em.output_elements = total
    em.layer_metrics = {"map_kind": "gelu", "map_elements": total,
                        "gelu_approximate": approximate, "kernel_source": "gelu_piecewise.c"}
    return em


def emit_gelu(node: Node, input_data: np.ndarray, tc: TileConfig) -> LayerEmission:
    """GELU: PyTorch BF16 reference by default; ``ATALLA_GELU_KERNEL=horner|tanh`` emits
    Aman's standalone AtallaC kernel (kernels/gelu.c / gelu_tanh.c) and runs it on the emulator.
    Method ``piecewise`` (the default with ``ATALLA_KERNEL_SOURCE=runtime``) emits
    kernels/gelu_piecewise.c through :func:`_emit_gelu_piecewise`.

    Kernel ADDR_TABLE layout (bytes from ADDR_TABLE=60), same as tests/kernels/test_gelu.py:
      +0 IN_GMEM, +4 OUT_GMEM, +8 tile_count, +12 sp_rows, +16 sdma_sp0, +20 tile_bytes,
      +24.. float32 coefficients (7 for horner, 11 for tanh).
    """
    p = tc.params
    total = int(p["total_elements"])
    flat = np.asarray(input_data, dtype=np.float32).flatten()[:total]
    if flat.size < total:
        pad = np.zeros(total, dtype=np.float32)
        pad[: flat.size] = flat
        flat = pad
    out_shape = get_node_shape(node)
    os = tuple(out_shape) if out_shape else (total,)
    # tile_planner records the method (and graph/overrides may rewrite it); env is the fallback.
    method = str(p.get("method") or gelu_kernel_method()).lower()
    if method in ("pytorch", "numpy", ""):
        method = "torch"

    if method == "piecewise":
        return _emit_gelu_piecewise(node, input_data, tc)

    if method == "torch":
        x = torch.from_numpy(flat).to(torch.bfloat16)
        try:
            y = torch.nn.functional.gelu(x, approximate="tanh")
        except TypeError:
            y = torch.nn.functional.gelu(x)
        y = y.float().numpy()
        em = LayerEmission()
        em.skip_emulator = True
        em.numpy_result = y.reshape(os)
        em.output_shape = os
        em.output_elements = total
        em.dram = DRAMWriter()
        em.layer_metrics = {"map_kind": "gelu", "gelu_method": "torch", "use_numpy": True}
        return em

    width = TILE
    rows = math.ceil(total / width)
    sp_rows = min(rows, 32)
    tile_count = math.ceil(rows / sp_rows)
    tile_bytes = sp_rows * width * 2
    sdma_sp0 = sdma_ctl_val(0, sp_rows, width, width)

    IN_GMEM = _place(0x1000, tile_count * tile_bytes)
    OUT_GMEM = _place(IN_GMEM + _align_data(tile_count * tile_bytes), tile_count * tile_bytes)

    img = DRAMWriter()
    img.u32(ADDR_TABLE + 0, IN_GMEM)
    img.u32(ADDR_TABLE + 4, OUT_GMEM)
    img.u32(ADDR_TABLE + 8, tile_count)
    img.u32(ADDR_TABLE + 12, sp_rows)
    img.u32(ADDR_TABLE + 16, sdma_sp0)
    img.u32(ADDR_TABLE + 20, tile_bytes)
    coeffs = _GELU_HORNER_WORDS if method == "horner" else _GELU_TANH_WORDS
    for i, c in enumerate(coeffs):
        img.u32(ADDR_TABLE + 24 + 4 * i, _f32_bits(c))

    padded = np.zeros(tile_count * sp_rows * width, dtype=np.float32)
    padded[: flat.size] = flat
    for i in range(padded.size):
        img.bf16(IN_GMEM + i * 2, float(padded[i]))

    em = LayerEmission()
    em.c_source = _ek.gelu_c(method=method)
    em.dram = img
    em.output_addr = OUT_GMEM
    em.output_shape = os
    em.output_elements = total
    em.layer_metrics = {
        "map_kind": "gelu",
        "gelu_method": method,
        "map_rows": int(rows),
        "map_width": int(width),
        "map_tiles": int(tile_count),
        "bytes_est_in": int(rows * width * 2),
        "bytes_est_out": int(rows * width * 2),
    }
    return em


# atalla_op values that emit_node dispatches (anything else returns None -> passthrough).
EMITTER_OPS = frozenset({
    "conv", "linear", "relu", "softmax", "maxpool", "adaptive_avg_pool", "matmul", "add",
    "mul", "atalla_sdpa", "layernorm", "gelu",
    "threshold_backward", "aten.threshold_backward.default",
    "sum_dim", "aten.sum.dim_IntList",
    "mse_loss", "aten.mse_loss.default",
    "mse_loss_backward", "aten.mse_loss_backward.default",
})

# atalla_op -> (kernel name, file under atalla-graph/kernels/, kind). ``None`` = NumPy/PyTorch only.
# Variants (gelu method, sdpa flash) are resolved by kernel_source_for().
_KERNEL_SOURCES = {
    "conv": ("gemm", "gemm.py", "generator"),          # im2col (functional_sim build_conv_tiled) + _gemm_c
    "linear": ("gemm", "gemm.py", "generator"),
    "matmul": ("gemm", "gemm.py", "generator"),
    "relu": ("relu", "relu.py", "generator"),
    "softmax": ("softmax", "softmax.py", "generator"),
    "maxpool": ("maxpool", "maxpool.py", "generator"),
    "add": ("add", "add.py", "generator"),
    "mul": ("mul", "mul.py", "generator"),
    "layernorm": ("layernorm", "layernorm.py", "generator"),
    "atalla_sdpa": ("flash_sdpa_n32d32", "flash_sdpa_n32d32.c", "static_c"),
    "gelu": ("gelu", "gelu.c", "static_c"),
    "threshold_backward": ("threshold_backward", "threshold_backward.c", "static_c"),
    "aten.threshold_backward.default": ("threshold_backward", "threshold_backward.c", "static_c"),
    "sum_dim": ("sum_dim", "sum_dim.c", "static_c"),
    "aten.sum.dim_IntList": ("sum_dim", "sum_dim.c", "static_c"),
    "mse_loss": ("mse_loss", "mse_loss.c", "static_c"),
    "aten.mse_loss.default": ("mse_loss", "mse_loss.c", "static_c"),
    "mse_loss_backward": ("mse_loss_backward", "mse_loss_backward.c", "static_c"),
    "aten.mse_loss_backward.default": ("mse_loss_backward", "mse_loss_backward.c", "static_c"),
    "adaptive_avg_pool": None,
}


def has_emitter(atalla_op: Optional[str]) -> bool:
    """True when :func:`emit_node` has an ``emit_<op>`` path for *atalla_op*."""
    return atalla_op in EMITTER_OPS


def kernel_source_for(atalla_op: Optional[str], tc: Optional[TileConfig]) -> Optional[Dict[str, str]]:
    """Which kernel generator / static C file *atalla_op* maps to (repo-relative ``source``)."""
    entry = _KERNEL_SOURCES.get(atalla_op)
    if entry is None:
        return None
    name, fname, kind = entry
    p = tc.params if tc is not None else {}
    if atalla_op == "gelu":
        method = str(p.get("method") or "torch").lower()
        if method == "tanh":
            name, fname = "gelu_tanh", "gelu_tanh.c"
        elif method == "piecewise":
            name, fname = "gelu_piecewise", "gelu_piecewise.c"
        elif method in ("torch", "pytorch", ""):
            return None
    if atalla_op == "atalla_sdpa" and not p.get("use_flash"):
        return None
    if kind == "generator" and _runtime_kernels():
        # ATALLA_KERNEL_SOURCE=runtime: the generator returns the standalone C file
        # (graph MaxPool2d runs kernels/pooling_nchw_max.c, see emit_maxpool).
        fname = "pooling_nchw_max.c" if atalla_op == "maxpool" else fname[:-3] + ".c"
        name, kind = fname[:-2], "static_c"
    return {"name": name, "source": f"atalla-graph/kernels/{fname}", "kind": kind}


def emit_node(node: Node, gm: GraphModule,
              activation_cache: Dict[str, np.ndarray]) -> Optional[LayerEmission]:
    tc = node.meta.get("tile_config")
    if tc is None or tc.params.get("pending"):
        return None

    atalla_op = node.meta.get("atalla_op")

    input_data = None
    if node.args:
        first_arg = node.args[0]
        if isinstance(first_arg, Node) and first_arg.name in activation_cache:
            input_data = activation_cache[first_arg.name]

    if input_data is None and atalla_op not in ("placeholder", "get_attr"):
        input_data = np.zeros(1, dtype=np.float32)

    if atalla_op == "conv":
        return emit_conv(node, gm, input_data, tc)
    elif atalla_op == "linear":
        return emit_linear(node, gm, input_data, tc)
    elif atalla_op == "relu":
        return emit_relu(node, input_data, tc)
    elif atalla_op == "softmax":
        return emit_softmax(node, input_data, tc)
    elif atalla_op == "maxpool":
        return emit_maxpool(node, input_data, tc)
    elif atalla_op in ("flatten", "dropout"):
        return None
    elif atalla_op == "adaptive_avg_pool":
        em = LayerEmission()
        em.skip_emulator = True
        shape = get_node_shape(node.args[0])
        if shape and len(shape) == 4:
            C = shape[1]
            t = torch.tensor(input_data.reshape(shape), dtype=torch.float32)
            result = torch.nn.functional.adaptive_avg_pool2d(t, 1)
            em.numpy_result = result.numpy().flatten()
        else:
            em.numpy_result = input_data.flatten()
        em.output_shape = em.numpy_result.shape
        em.output_elements = em.numpy_result.size
        return em
    elif atalla_op == "matmul":
        return emit_matmul(node, gm, input_data, activation_cache, tc)
    elif atalla_op == "add":
        return emit_add(node, activation_cache, tc)
    elif atalla_op == "mul":
        return emit_mul(node, activation_cache, tc)
    elif atalla_op == "atalla_sdpa":
        return emit_sdpa(node, gm, activation_cache, tc)
    elif atalla_op == "layernorm":
        return emit_layernorm(node, gm, input_data, activation_cache, tc)
    elif atalla_op == "gelu":
        return emit_gelu(node, input_data, tc)
    elif atalla_op in ("threshold_backward", "aten.threshold_backward.default"):
        return emit_threshold_backward(node, activation_cache, tc)
    elif atalla_op in ("sum_dim", "aten.sum.dim_IntList"):
        return emit_sum_dim(node, input_data, tc)
    elif atalla_op in ("mse_loss", "aten.mse_loss.default"):
        return emit_mse_loss(node, activation_cache, tc)
    elif atalla_op in ("mse_loss_backward", "aten.mse_loss_backward.default"):
        return emit_mse_loss_backward(node, activation_cache, tc)

    return None


# ---------------------------------------------------------------------------
# Compilation pipeline: .c -> ppci atalla_cc -> .s -> build_compiler.compile_asm -> .in
# PPCI may emit 4-wide groups or linear asm; build_compiler.schedule_program produces
# the final latency- and hazard-aware packets encoded into the .in instr section.
# ---------------------------------------------------------------------------

def compile_c(c_source: str, work_dir: str, tag: str) -> str:
    """Compile AtallaC source to raw ppci .s assembly text."""
    os.makedirs(work_dir, exist_ok=True)
    c_path = os.path.join(work_dir, f"{tag}.c")
    s_path = os.path.join(work_dir, f"{tag}.s")

    Path(c_path).write_text(c_source)

    env = {**os.environ, "PYTHONPATH": str(_COMPILER)}
    result = subprocess.run(
        [sys.executable, "-m", "ppci", "atalla_cc", "-m", "atalla",
         "-I", str(Path(__file__).resolve().parents[1] / "kernels"),
         "-S", c_path, "-o", s_path],
        capture_output=True, text=True, env=env,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ppci compile failed for {tag}:\n{result.stderr[-2000:]}"
        )

    asm = Path(s_path).read_text()
    check_scalar_immediates(asm, tag)
    return asm


# Scalar I-type instructions carry a signed 12-bit immediate (functional_sim
# decode: ``sign_extend(get_bits(instr, 34, 23), 12)``), but the ppci atalla
# backend selects them for any constant < 4096 (``instructions.py``,
# ``condition=lambda t: ... .value < 4096``). ``addi_s x, x, 2048`` therefore
# executes as ``- 2048``. Refuse to run such code instead of producing garbage.
_IMM12_RE = re.compile(
    r"^\s*((?:addi|subi|muli|divi|andi|ori|xori|modi)_s)\s+x\d+\s*,\s*x\d+\s*,\s*(-?\d+)\s*$",
    re.MULTILINE,
)


def find_imm12_overflows(asm_text: str) -> list:
    """Return ``(mnemonic, imm)`` for scalar I-type ops whose immediate does not
    fit the signed 12-bit field (i.e. would be sign-wrapped by the decoder)."""
    bad = []
    for m in _IMM12_RE.finditer(asm_text):
        imm = int(m.group(2))
        if not -2048 <= imm <= 2047:
            bad.append((m.group(1), imm))
    return bad


def check_scalar_immediates(asm_text: str, tag: str) -> None:
    if os.environ.get("ATALLA_ALLOW_IMM12_OVERFLOW", "0") == "1":
        return
    bad = find_imm12_overflows(asm_text)
    if bad:
        shown = ", ".join(f"{mn} {imm}" for mn, imm in bad[:6])
        raise RuntimeError(
            f"{tag}: compiler emitted {len(bad)} scalar immediate(s) outside the signed "
            f"12-bit range [-2048, 2047] ({shown}); the emulator/RTL would execute them "
            "sign-wrapped (e.g. 2048 -> -2048). Materialise the constant in an int local "
            "so the kernel uses a register operand (see docs/maxpool_multichannel_fix.md). "
            "Set ATALLA_ALLOW_IMM12_OVERFLOW=1 to bypass this check."
        )


# Packetizer choice and the legality audit live in codegen/packet_legality.py
# (rules and RTL citations: docs/packet_legality.md).  Re-exported here because
# callers and tests reach them through c_emitter.
PACKETIZERS = _pl.PACKETIZERS
PACKETIZER_ENV = _pl.PACKETIZER_ENV
packetizer_choice = _pl.packetizer_choice


def _use_in_tree_ppci() -> None:
    """Make the in-process ``ppci`` import resolve to ``_COMPILER`` (see
    ``packet_legality.use_in_tree_ppci``)."""
    _pl.use_in_tree_ppci(_COMPILER)


def _compile_compiler_compact(raw_s: str):
    """Compiler packetizer, then drop the all-NOP latency-stall rows.

    Runs ``build_compiler.compile_packetized_asm`` unchanged (so branch lowering
    and bootstrap stay the upstream ones), takes the instructions, labels and
    packets it was about to encode, removes the rows with no instruction and
    re-encodes with the simulator's ``relocate_and_encode``.  Row
    contents and order are untouched, so the result passes the same legality
    audit; the dependency a stall row covered is left to the RTL scoreboard
    (docs/packet_legality.md section 5).
    """
    seen = {}
    orig = _bc.relocate_and_encode

    def spy(instructions, packets, labels):
        seen.update(instructions=instructions, packets=packets, labels=labels)
        return orig(instructions, packets, labels)

    _bc.relocate_and_encode = spy
    try:
        _text, ready, _packets = _bc.compile_packetized_asm(raw_s)
    finally:
        _bc.relocate_and_encode = orig
    if not seen:
        raise RuntimeError("compile_packetized_asm no longer encodes through "
                           "relocate_and_encode; update _compile_compiler_compact")
    instructions, labels = seen["instructions"], seen["labels"]
    packets = [p for p in seen["packets"] if p]
    _bc._validate_prepacked(packets, instructions, labels)
    encoded = orig(instructions, packets, labels)
    text = render_testfile(_bc.emit_packet_format(packets, instructions, encoded), "")
    return text, ready, packets


def assemble_asm(raw_s: str, packetizer: Optional[str] = None):
    """Schedule and encode ppci assembly with the selected packetizer.

    Returns ``(in_text, packets, packetizer)``; ``packets`` holds instruction
    indices per row (an empty list is a latency-stall row).
    """
    packetizer = packetizer or packetizer_choice()
    if packetizer == "legacy":
        in_content, _ready, packets = _bc.compile_asm(raw_s)
    else:
        _use_in_tree_ppci()
        if packetizer == "compiler-compact":
            in_content, _ready, packets = _compile_compiler_compact(raw_s)
        else:
            in_content, _ready, packets = _bc.compile_packetized_asm(raw_s)
    return in_content, packets, packetizer


def compile_and_assemble(emission: LayerEmission, work_dir: str,
                         tag: str) -> str:
    """Compile C source (if present) or use pre-built instr_text.

    Default (``ATALLA_PACKETIZER`` unset or ``compiler``): the compiler's
    packetizer (``build_compiler.compile_packetized_asm`` ->
    ``ppci.arch.atalla.packetizer``) schedules the assembly, the same packetizer
    ``atalla_cc -p`` and the ELF path use.  ``ATALLA_PACKETIZER=legacy`` is the
    old ``build_compiler.compile_asm`` / ``schedule_program`` path, whose rows
    break the RTL packet rules.  Every image is audited with the compiler's
    ``ci/packet_legality.py``; the record lands in ``emission.packet_legality``
    (``ATALLA_PACKET_AUDIT=0`` skips the audit, and a default run then fails the
    strict verdict as unaudited).
    """
    if emission.c_source:
        raw_s = compile_c(emission.c_source, work_dir, tag)
        check_vector_spill_band(raw_s, emission.dram, tag)
        in_content, packets, emission.packetizer = assemble_asm(raw_s)
        n_pkt = len(packets)
        n_slot = sum(len(p) for p in packets)
        emission.sched_packets = n_pkt
        emission.sched_slots_filled = n_slot
        emission.sched_slot_efficiency = (n_slot / (n_pkt * 4.0)) if n_pkt else 0.0
        emission.sched_slot_histogram = {
            str(k): v for k, v in sorted(Counter(len(p) for p in packets).items())
        }
        # compile_asm returns a complete .in file; strip the .data section
        # since render_in_file will add the populated DRAMWriter data
        emission.instr_text = in_content.split("\n.data")[0].strip()
        emission.packet_legality = None
        if os.environ.get("ATALLA_PACKET_AUDIT", "1").strip().lower() not in ("0", "no", "false", "off"):
            emission.packet_legality = _pl.audit_instr_text(emission.instr_text)
    return emission.instr_text


def render_in_file(emission: LayerEmission) -> str:
    """Render a LayerEmission to a complete .in file string."""
    data_text = emission.dram.render_data_mem(include_zeros=True)
    return render_testfile(emission.instr_text, data_text)
