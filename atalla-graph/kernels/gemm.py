"""AtallaC tiled GEMM kernel: C += A × B with 32×32 tiles.

Two schedules are generated from the same DRAM layout (``_write_gemm_*`` in
``codegen/c_emitter.py``), selected by ``ATALLA_GEMM_SCHEDULE``:

``baseline`` (default, unchanged output)
    Loop order ``mi > ni > ki``.  Every K step DMAs the zero row (SP0), the
    weight tile (SP1), the A tile (SP0) and the C tile (SP1), runs ``tile_m``
    ``gemm`` rows and stores the C tile back.  Scratchpad roles: SP0 = zero row
    + A, SP1 = W then C.

``weight_stationary``
    Loop order ``ni > ki > mi``: each weight tile is DMA'd into SP1 and pushed
    into the array (32 ``lw.vi``) once per (ni, ki) and then reused by all
    ``M_tiles`` row tiles.  Because C cannot stay resident across ``ki`` (one
    tile per scratchpad, and SP0 is reused by every mi), the C tile makes a
    DRAM round trip per (ni, ki, mi), exactly as in ``baseline``; for
    ``K_tiles == 1`` that is the single load/store ``double_buffer`` also does.
    Scratchpad roles as in ``double_buffer`` (SP0 = C, SP1 = W then A); the
    zero row is only DMA'd for partial-N tiles and ``push_weights`` is shared.

``auto``
    Per-GEMM selection rule (:func:`auto_schedule`): ``weight_stationary`` when
    the weight-tile pushes it saves are estimated to cost more cycles than the
    C-tile DRAM round trips it adds, else ``double_buffer``.  The two cycle
    costs are calibrated on atalla-sim (docs/gemm_schedule_cycle_study.md
    section 10); with them the rule is ``M_tiles > 1``.

``double_buffer``
    Same loop order and the same arithmetic, but the C tile is resident in SP0
    for the whole K sweep (one load before ``ki = 0``, one store after the last
    K step) while W and A stream through SP1.  The next K step's weight tile is
    DMA'd into SP1 as soon as the current tile's ``gemm`` rows have consumed
    the A tile, before the loop bookkeeping, so the only DMA issued between
    two row loops is the A tile.  The inner ``load_weights`` loop is unrolled
    by 2.  See ``docs/experiments/gemm_double_buffer_2026-11.md``.

Why the buffers are assigned this way: the core has two single-tile
scratchpads (32 rows × 32 lanes each) and the systolic array holds one weight
tile, so a 32×32×32 K step needs three tile buffers (A, C, next W) for a true
DMA/compute overlap and only two exist.  C therefore owns SP0 and W/A share
SP1.  (Before functional_sim PR #3 the simulator also reset its ``lw.vi``
column counter on an SP1 DMA, which forced weights through SP1; that reset is
gone, so the assignment is now only a buffer-count choice.)

Weight-load order: since functional_sim PR #3 (30d9f2c) / compiler PR #18
every ``lw.vi`` inserts its vector at systolic column 0 and shifts the older
columns right; nothing (DMA included) resets or clears the buffer.  Both
schedules therefore push the 32 SP1 rows last-to-first (``tile_sz-1 .. 0``) so
that after the 32nd load column ``j`` holds W' row ``j``.  All 32 rows are
always pushed (partial-N rows are zero-padded first), so no column of the
previous tile survives.  The loops use the same idiom as the compiler's
``test_validation_kernels/gemm_tiled_baseline.c``::

    int wi = tile_sz;
    while (wi > 0) { wi = wi - 1; ... }

Do not write the loop as ``while (wi >= 0)``: the functional simulator
compares ``blt.s``/``bge.s`` operands as unsigned 32-bit values, so a counter
that goes to -1 never exits (docs/experiments/signed_branch_countdown_repro.md).

``ATALLA_GEMM_LWVI_ORDER`` (default ``last``) selects this order.  ``first``
generates the pre-PR #3 loops (rows ``0 .. tile_sz-1``) for a functional sim
older than 30d9f2c, e.g. the f159f0d pin used until 2026-11-29; it is wrong on
the current pins and on atalla-sim.
"""

import math
import os

from .common import ADDR_TABLE, TILE, sdma_ctl_expr, runtime_kernels
from .source import read_kernel

SCHEDULES = ("baseline", "double_buffer", "weight_stationary", "auto")
SCHEDULE_ENV = "ATALLA_GEMM_SCHEDULE"


LWVI_ORDER_ENV = "ATALLA_GEMM_LWVI_ORDER"


def lwvi_order() -> str:
    """``last`` (default: rows 31..0, for ``lw.vi`` that shifts in at column 0,
    i.e. the current pins and atalla-sim) or ``first`` (rows 0..31, functional
    sim older than 30d9f2c)."""
    v = os.environ.get(LWVI_ORDER_ENV, "").strip().lower() or "last"
    if v not in ("first", "last"):
        raise ValueError(f"{LWVI_ORDER_ENV}={v!r}: expected first or last")
    return v


def gemm_schedule() -> str:
    """Schedule selected by ``ATALLA_GEMM_SCHEDULE`` (unset/empty = ``baseline``)."""
    v = os.environ.get(SCHEDULE_ENV, "").strip().lower()
    if not v:
        return "baseline"
    if v not in SCHEDULES:
        raise ValueError(f"{SCHEDULE_ENV}={v!r}: expected one of {', '.join(SCHEDULES)}")
    return v


def gemm_c(M: int, N: int, K: int, schedule: str | None = None) -> str:
    """Generate AtallaC for tiled GEMM reading config from ADDR_TABLE.

    RHS DRAM matches ``_write_gemm_rhs_weight``: logical ``(K,N)`` weights are
    stored as ``(N,K)`` row-major with each row padded to ``k_stride`` columns
    (multiple of ``TILE``).  ``A`` uses the same inner stride.  SDMA
    ``full_cols`` must match that stride so row-to-row steps in GMEM are correct
    when ``K < TILE``.

    ``schedule`` overrides ``ATALLA_GEMM_SCHEDULE`` (see module docstring).

    With ``ATALLA_KERNEL_SOURCE=runtime`` and no explicit ``schedule`` the standalone
    runtime-configured ``gemm.c`` is returned unchanged for every shape (baseline loop
    order; tile sizes and SDMA words come from ``common.gemm_params``).  An explicit
    ``schedule`` always selects the generated kernel.
    """
    if schedule is None and runtime_kernels():
        return read_kernel("gemm.c")
    sched = gemm_schedule() if schedule is None else schedule
    if sched == "baseline":
        return _gemm_c_baseline(M, N, K)
    if sched == "double_buffer":
        return _gemm_c_double_buffer(M, N, K)
    if sched == "weight_stationary":
        return _gemm_c_weight_stationary(M, N, K)
    if sched == "auto":
        return gemm_c(M, N, K, schedule=auto_schedule(M, N, K))
    raise ValueError(f"unknown GEMM schedule {sched!r}; expected one of {', '.join(SCHEDULES)}")


def _gemm_c_baseline(M: int, N: int, K: int) -> str:
    tm1 = min(TILE, M) - 1
    tn1 = min(TILE, N) - 1
    tk1 = min(TILE, K) - 1
    tile_m = min(TILE, M)
    tile_n = min(TILE, N)
    tile_k = min(TILE, K)
    k_stride = int(math.ceil(max(K, 1) / TILE) * TILE)
    sdma_a_s = sdma_ctl_expr("sdma_ctl_a", 0, tile_m, tile_k, k_stride)
    # W' is (N, k_stride) row-major: each GMEM row is one output channel; tile is
    # tile_n channels × tile_k K coefficients (not tile_k × tile_n).
    sdma_w_s = sdma_ctl_expr("sdma_ctl_w", 1, tile_n, tile_k, k_stride)
    sdma_c_s = sdma_ctl_expr("sdma_ctl_c", 1, tile_m, tile_n, N)
    # SP0: one row of TILE zeros for padding partial-N tails in weight SP1.
    sdma_z_s = sdma_ctl_expr("sdma_ctl_z", 0, 1, TILE, TILE)

    return (
        "void load_weight_tile(int sp_w, int w_addr, int sdma_ctl_w) {\n"
        f"    int* cfg_tbl = (int*){ADDR_TABLE};\n"
        "    int z_addr = *(cfg_tbl + 10);\n"
        "    int tile_sz = *(cfg_tbl + 9);\n"
        f"{sdma_z_s}"
        "    scpad_load(0, z_addr, sdma_ctl_z);\n"
        f"    vec zrow = vector_load(0, 0, {TILE - 1}, 0);\n"
        "    scpad_load(sp_w, w_addr, sdma_ctl_w);\n"
        f"    int wn = {tile_n};\n"
        "    while (wn < tile_sz) {\n"
        f"        vector_store(zrow, sp_w, wn, {tk1}, 1);\n"
        "        wn = wn + 1;\n"
        "    }\n"
        # Last-to-first: lw.vi shifts in at column 0 (see module docstring).
        + (
            "    int wi = tile_sz;\n"
            "    while (wi > 0) {\n"
            "        wi = wi - 1;\n"
            f"        vec wvec = vector_load(sp_w, wi, {tk1}, 1);\n"
            "        load_weights(wvec);\n"
            "    }\n"
            if lwvi_order() == "last" else
            "    int wi = 0;\n"
            "    while (wi < tile_sz) {\n"
            f"        vec wvec = vector_load(sp_w, wi, {tk1}, 1);\n"
            "        load_weights(wvec);\n"
            "        wi = wi + 1;\n"
            "    }\n"
        ) +
        "}\n"
        "\n"
        "int main() {\n"
        f"    int* cfg = (int*){ADDR_TABLE};\n"
        "    int A_GMEM = *(cfg + 0);\n"
        "    int W_GMEM = *(cfg + 1);\n"
        "    int C_GMEM = *(cfg + 2);\n"
        "    int gM = *(cfg + 3);\n"
        "    int gN = *(cfg + 4);\n"
        "    int gK = *(cfg + 5);\n"
        "    int M_tiles = *(cfg + 6);\n"
        "    int N_tiles = *(cfg + 7);\n"
        "    int K_tiles = *(cfg + 8);\n"
        "    int tile_sz = *(cfg + 9);\n"
        "\n"
        "    int all_mask = -1;\n"
        "    int sp_a = 0;\n"
        "    int sp_w = 0;\n"
        "    int sp_c = 0;\n"
        f"{sdma_a_s}"
        f"{sdma_w_s}"
        f"{sdma_c_s}"
        "\n"
        "    int mi = 0;\n"
        "    while (mi < M_tiles) {\n"
        "        int ni = 0;\n"
        "        while (ni < N_tiles) {\n"
        "            int ki = 0;\n"
        "            while (ki < K_tiles) {\n"
        "                int a_off = mi * tile_sz * gK + ki * tile_sz;\n"
        "                int a_byte = a_off * 2;\n"
        "                int a_addr = A_GMEM + a_byte;\n"
        "\n"
        "                int w_off = ni * tile_sz * gK + ki * tile_sz;\n"
        "                int w_byte = w_off * 2;\n"
        "                int w_addr = W_GMEM + w_byte;\n"
        "\n"
        "                load_weight_tile(sp_w, w_addr, sdma_ctl_w);\n"
        "\n"
        "                scpad_load(sp_a, a_addr, sdma_ctl_a);\n"
        "\n"
        "                int c_off = mi * tile_sz * gN + ni * tile_sz;\n"
        "                int c_byte = c_off * 2;\n"
        "                int c_addr = C_GMEM + c_byte;\n"
        "                scpad_load(sp_c, c_addr, sdma_ctl_c);\n"
        "\n"
        "                int ri = 0;\n"
        f"                while (ri < {tile_m}) {{\n"
        f"                    vec a_row = vector_load(sp_a, ri, {tk1}, 0);\n"
        f"                    vec c_row = vector_load(sp_c, ri, {tn1}, 1);\n"
        "\n"
        "                    vec result = gemm(a_row, c_row, all_mask);\n"
        "\n"
        f"                    vector_store(result, sp_c, ri, {tn1}, 1);\n"
        "                    ri = ri + 1;\n"
        "                }\n"
        "\n"
        "                scpad_store(sp_c, c_addr, sdma_ctl_c);\n"
        "                ki = ki + 1;\n"
        "            }\n"
        "\n"
        "            ni = ni + 1;\n"
        "        }\n"
        "        mi = mi + 1;\n"
        "    }\n"
        "\n"
        "    atalla_halt();\n"
        "    return 0;\n"
        "}\n"
    )


def _fetch_weight_tile_c(tile_n: int, tk1: int, sdma_z_s: str) -> str:
    """``fetch_weight_tile``: DMA one W' tile into SP1 (and zero-pad partial-N rows).

    The zero row is only DMA'd when ``tile_n < TILE``; a full tile needs no
    padding, so the baseline's unconditional 64-byte zero-row DMA per K step is
    dropped.  The zero row goes through SP1 row 0 *before* the weight DMA (which
    then overwrites it) so SP0, which holds the resident C tile, is never touched.
    """
    if tile_n >= TILE:
        return (
            "void fetch_weight_tile(int sp_s, int w_addr, int sdma_ctl_w) {\n"
            "    scpad_load(sp_s, w_addr, sdma_ctl_w);\n"
            "}\n"
        )
    return (
        "void fetch_weight_tile(int sp_s, int w_addr, int sdma_ctl_w) {\n"
        f"    int* cfg_tbl = (int*){ADDR_TABLE};\n"
        "    int z_addr = *(cfg_tbl + 10);\n"
        "    int tile_sz = *(cfg_tbl + 9);\n"
        f"{sdma_z_s}"
        "    scpad_load(sp_s, z_addr, sdma_ctl_z);\n"
        f"    vec zrow = vector_load(sp_s, 0, {TILE - 1}, 1);\n"
        "    scpad_load(sp_s, w_addr, sdma_ctl_w);\n"
        f"    int wn = {tile_n};\n"
        "    while (wn < tile_sz) {\n"
        f"        vector_store(zrow, sp_s, wn, {tk1}, 1);\n"
        "        wn = wn + 1;\n"
        "    }\n"
        "}\n"
    )


def _push_weights_c(tk1: int) -> str:
    """``push_weights``: 32 × ``load_weights`` from SP1, unrolled by 2.

    ``tile_sz`` is always ``TILE`` (32, even).  Order is last-to-first (row
    ``tile_sz-1`` first, row 0 last) because ``lw.vi`` shifts in at column 0
    (see module docstring).
    ``ATALLA_GEMM_LWVI_ORDER=first`` restores the pre-PR #3 first-to-last order.
    """
    if lwvi_order() == "first":
        return (
            "void push_weights(int sp_s, int tile_sz) {\n"
            "    int wi = 0;\n"
            "    while (wi < tile_sz) {\n"
            f"        vec w0 = vector_load(sp_s, wi, {tk1}, 1);\n"
            "        load_weights(w0);\n"
            "        int wi1 = wi + 1;\n"
            f"        vec w1 = vector_load(sp_s, wi1, {tk1}, 1);\n"
            "        load_weights(w1);\n"
            "        wi = wi + 2;\n"
            "    }\n"
            "}\n"
        )
    return (
        "void push_weights(int sp_s, int tile_sz) {\n"
        "    int wi = tile_sz;\n"
        "    while (wi > 0) {\n"
        "        wi = wi - 1;\n"
        f"        vec w1 = vector_load(sp_s, wi, {tk1}, 1);\n"
        "        load_weights(w1);\n"
        "        wi = wi - 1;\n"
        f"        vec w0 = vector_load(sp_s, wi, {tk1}, 1);\n"
        "        load_weights(w0);\n"
        "    }\n"
        "}\n"
    )


def _gemm_c_double_buffer(M: int, N: int, K: int) -> str:
    tn1 = min(TILE, N) - 1
    tk1 = min(TILE, K) - 1
    tile_m = min(TILE, M)
    tile_n = min(TILE, N)
    tile_k = min(TILE, K)
    k_stride = int(math.ceil(max(K, 1) / TILE) * TILE)
    # SP1 streams W (consumed into the systolic array) and then A for each K step.
    sdma_a_s = sdma_ctl_expr("sdma_ctl_a", 1, tile_m, tile_k, k_stride)
    sdma_w_s = sdma_ctl_expr("sdma_ctl_w", 1, tile_n, tile_k, k_stride)
    # SP0 holds the C tile for the whole K sweep.
    sdma_c_s = sdma_ctl_expr("sdma_ctl_c", 0, tile_m, tile_n, N)
    sdma_z_s = sdma_ctl_expr("sdma_ctl_z", 1, 1, TILE, TILE)

    return (
        f"{_fetch_weight_tile_c(tile_n, tk1, sdma_z_s)}"
        "\n"
        f"{_push_weights_c(tk1)}"
        "\n"
        "int main() {\n"
        f"    int* cfg = (int*){ADDR_TABLE};\n"
        "    int A_GMEM = *(cfg + 0);\n"
        "    int W_GMEM = *(cfg + 1);\n"
        "    int C_GMEM = *(cfg + 2);\n"
        "    int gM = *(cfg + 3);\n"
        "    int gN = *(cfg + 4);\n"
        "    int gK = *(cfg + 5);\n"
        "    int M_tiles = *(cfg + 6);\n"
        "    int N_tiles = *(cfg + 7);\n"
        "    int K_tiles = *(cfg + 8);\n"
        "    int tile_sz = *(cfg + 9);\n"
        "\n"
        "    int all_mask = -1;\n"
        "    int sp_c = 0;\n"
        "    int sp_s = 0;\n"
        # K-step byte stride along a row of A / W' (tile_sz BF16).  Kept in a
        # register: the compiler encodes `reg + const` below 4096 as addi_s with a
        # signed 12-bit immediate (docs/add_kernel_multitile_fix.md).
        "    int k_step = tile_sz * 2;\n"
        f"{sdma_a_s}"
        f"{sdma_w_s}"
        f"{sdma_c_s}"
        "\n"
        "    int mi = 0;\n"
        "    while (mi < M_tiles) {\n"
        "        int ni = 0;\n"
        "        while (ni < N_tiles) {\n"
        "            int c_off = mi * tile_sz * gN + ni * tile_sz;\n"
        "            int c_byte = c_off * 2;\n"
        "            int c_addr = C_GMEM + c_byte;\n"
        "            scpad_load(sp_c, c_addr, sdma_ctl_c);\n"
        "\n"
        "            int a_off = mi * tile_sz * gK;\n"
        "            int a_byte = a_off * 2;\n"
        "            int a_addr = A_GMEM + a_byte;\n"
        "            int w_off = ni * tile_sz * gK;\n"
        "            int w_byte = w_off * 2;\n"
        "            int w_addr = W_GMEM + w_byte;\n"
        "\n"
        "            fetch_weight_tile(sp_s, w_addr, sdma_ctl_w);\n"
        "\n"
        "            int ki = 0;\n"
        "            while (ki < K_tiles) {\n"
        "                push_weights(sp_s, tile_sz);\n"
        "\n"
        "                scpad_load(sp_s, a_addr, sdma_ctl_a);\n"
        "\n"
        "                int ri = 0;\n"
        f"                while (ri < {tile_m}) {{\n"
        f"                    vec a_row = vector_load(sp_s, ri, {tk1}, 1);\n"
        f"                    vec c_row = vector_load(sp_c, ri, {tn1}, 0);\n"
        "\n"
        "                    vec result = gemm(a_row, c_row, all_mask);\n"
        "\n"
        f"                    vector_store(result, sp_c, ri, {tn1}, 0);\n"
        "                    ri = ri + 1;\n"
        "                }\n"
        "\n"
        "                ki = ki + 1;\n"
        "                a_addr = a_addr + k_step;\n"
        "                w_addr = w_addr + k_step;\n"
        "                if (ki < K_tiles) {\n"
        "                    fetch_weight_tile(sp_s, w_addr, sdma_ctl_w);\n"
        "                }\n"
        "            }\n"
        "\n"
        "            scpad_store(sp_c, c_addr, sdma_ctl_c);\n"
        "            ni = ni + 1;\n"
        "        }\n"
        "        mi = mi + 1;\n"
        "    }\n"
        "\n"
        "    atalla_halt();\n"
        "    return 0;\n"
        "}\n"
    )


def _tiles(M: int, N: int, K: int):
    tm, tn, tk = min(TILE, M), min(TILE, N), min(TILE, K)
    return (math.ceil(M / TILE), math.ceil(N / TILE), math.ceil(K / TILE), tm, tn, tk)


def gemm_traffic(M: int, N: int, K: int, schedule: str) -> dict:
    """Analytic per-GEMM DMA/systolic counts (BF16, 32x32 tiles, as generated).

    Returns ``bytes_loaded``, ``bytes_written``, ``sdma`` (scpad_load + scpad_store
    issued) and ``lw_vi`` (``load_weights`` retired).
    """
    Mt, Nt, Kt, tm, tn, tk = _tiles(M, N, K)
    W = 2 * tn * tk
    A = 2 * tm * tk
    C = 2 * tm * tn
    zp = 1 if tn < TILE else 0
    steps = Mt * Nt * Kt
    if schedule == "baseline":
        return dict(bytes_loaded=steps * (64 + W + A + C), bytes_written=steps * C,
                    sdma=steps * 5, lw_vi=steps * TILE)
    if schedule == "double_buffer":
        return dict(bytes_loaded=steps * (64 * zp + W + A) + Mt * Nt * C,
                    bytes_written=Mt * Nt * C,
                    sdma=steps * (2 + zp) + Mt * Nt * 2, lw_vi=steps * TILE)
    if schedule == "weight_stationary":
        return dict(bytes_loaded=Nt * Kt * (64 * zp + W) + steps * (A + C),
                    bytes_written=steps * C,
                    sdma=Nt * Kt * (1 + zp) + steps * 3, lw_vi=Nt * Kt * TILE)
    if schedule == "auto":
        return gemm_traffic(M, N, K, auto_schedule(M, N, K))
    raise ValueError(schedule)


# Calibration of ``auto_schedule`` (cycles, atalla-sim a7f2209, -O0, default machine
# config, 46 shapes; least-squares fit in cycle_runs/sim_a7f2209_shapes/auto_fit.json,
# docs/gemm_schedule_cycle_study.md section 10).  Refit with cycle_sim/analyze_shapes.py
# if the kernels, the compiler flags or the simulator change.
AUTO_PUSH_CYCLES = 2575.0        # one weight-tile fetch + 32 lw.vi, full-N tile
AUTO_PUSH_PAD_ROW_CYCLES = 46.4  # extra per zero-padded weight row (tile_n < 32)
AUTO_C_TRIP_CYCLES = 128.0       # one C tile DRAM load + store, fixed part
AUTO_C_TRIP_ROW_CYCLES = 16.25   # ... per C row (tile_m)


def schedule_cycle_delta(M: int, N: int, K: int) -> float:
    """Estimated ``cycles(weight_stationary) - cycles(double_buffer)`` for one GEMM.

    ``weight_stationary`` fetches and pushes each weight tile once per (ni, ki)
    instead of once per (mi, ni, ki): it saves ``(Mt-1)*Nt*Kt`` pushes.  It gives
    up C residency across K, which adds ``Mt*Nt*(Kt-1)`` C-tile round trips.
    Negative means ``weight_stationary`` is estimated faster.
    """
    Mt, Nt, Kt, tm, tn, _tk = _tiles(M, N, K)
    pushes_saved = (Mt - 1) * Nt * Kt
    c_trips_added = Mt * Nt * (Kt - 1)
    saved = pushes_saved * (AUTO_PUSH_CYCLES + AUTO_PUSH_PAD_ROW_CYCLES * (TILE - tn))
    added = c_trips_added * (AUTO_C_TRIP_CYCLES + AUTO_C_TRIP_ROW_CYCLES * tm)
    return added - saved


def auto_schedule(M: int, N: int, K: int) -> str:
    """Per-GEMM selection rule between ``double_buffer`` and ``weight_stationary``.

    Picks ``weight_stationary`` iff :func:`schedule_cycle_delta` is negative.  A
    push costs about 2,575 cycles and a full C-tile round trip about 650, so the
    saved pushes outweigh the added round trips whenever ``M_tiles > 1``
    (``(Mt-1)*Kt*2575 > Mt*(Kt-1)*650`` for every ``Mt >= 2``), and with
    ``M_tiles == 1`` nothing is saved and ``double_buffer`` is chosen.

    Until 2026-11-29 the rule compared DMA bytes (``gemm_traffic``) instead of
    cycles.  That picked ``double_buffer`` for every multi-M GEMM with
    ``K_tiles > 1`` (64x64x64, AlexNetSmall's wider convolutions), where
    ``double_buffer`` measured 9 to 32% more cycles than ``weight_stationary``:
    bytes weigh a C-tile transfer like a weight tile, but a weight tile also
    costs 32 ``lw.vi`` and their loop.
    """
    return "weight_stationary" if schedule_cycle_delta(M, N, K) < 0 else "double_buffer"


def _gemm_c_weight_stationary(M: int, N: int, K: int) -> str:
    tn1 = min(TILE, N) - 1
    tk1 = min(TILE, K) - 1
    tile_m = min(TILE, M)
    tile_n = min(TILE, N)
    tile_k = min(TILE, K)
    k_stride = int(math.ceil(max(K, 1) / TILE) * TILE)
    # SP1 streams W (pushed into the array once per (ni, ki)) and then each A tile.
    sdma_a_s = sdma_ctl_expr("sdma_ctl_a", 1, tile_m, tile_k, k_stride)
    sdma_w_s = sdma_ctl_expr("sdma_ctl_w", 1, tile_n, tile_k, k_stride)
    # SP0 holds the C tile of the current (mi, ni); it round-trips per K step.
    sdma_c_s = sdma_ctl_expr("sdma_ctl_c", 0, tile_m, tile_n, N)
    sdma_z_s = sdma_ctl_expr("sdma_ctl_z", 1, 1, TILE, TILE)

    return (
        f"{_fetch_weight_tile_c(tile_n, tk1, sdma_z_s)}"
        "\n"
        f"{_push_weights_c(tk1)}"
        "\n"
        "int main() {\n"
        f"    int* cfg = (int*){ADDR_TABLE};\n"
        "    int A_GMEM = *(cfg + 0);\n"
        "    int W_GMEM = *(cfg + 1);\n"
        "    int C_GMEM = *(cfg + 2);\n"
        "    int gM = *(cfg + 3);\n"
        "    int gN = *(cfg + 4);\n"
        "    int gK = *(cfg + 5);\n"
        "    int M_tiles = *(cfg + 6);\n"
        "    int N_tiles = *(cfg + 7);\n"
        "    int K_tiles = *(cfg + 8);\n"
        "    int tile_sz = *(cfg + 9);\n"
        "\n"
        "    int all_mask = -1;\n"
        "    int sp_c = 0;\n"
        "    int sp_s = 0;\n"
        # Byte strides held in registers (no large addi_s immediates).
        "    int k_step = tile_sz * 2;\n"
        "    int a_mstep = tile_sz * gK * 2;\n"
        "    int c_mstep = tile_sz * gN * 2;\n"
        f"{sdma_a_s}"
        f"{sdma_w_s}"
        f"{sdma_c_s}"
        "\n"
        "    int ni = 0;\n"
        "    while (ni < N_tiles) {\n"
        "            int w_off = ni * tile_sz * gK;\n"
        "            int w_byte = w_off * 2;\n"
        "            int w_addr = W_GMEM + w_byte;\n"
        "            int c_noff = ni * tile_sz * 2;\n"
        "            int c_naddr = C_GMEM + c_noff;\n"
        "            int a_kaddr = A_GMEM;\n"
        "\n"
        "            int ki = 0;\n"
        "            while (ki < K_tiles) {\n"
        "                fetch_weight_tile(sp_s, w_addr, sdma_ctl_w);\n"
        "                push_weights(sp_s, tile_sz);\n"
        "\n"
        "                int a_addr = a_kaddr;\n"
        "                int c_addr = c_naddr;\n"
        "                int mi = 0;\n"
        "                while (mi < M_tiles) {\n"
        "                    scpad_load(sp_c, c_addr, sdma_ctl_c);\n"
        "                    scpad_load(sp_s, a_addr, sdma_ctl_a);\n"
        "\n"
        "                    int ri = 0;\n"
        f"                    while (ri < {tile_m}) {{\n"
        f"                        vec a_row = vector_load(sp_s, ri, {tk1}, 1);\n"
        f"                        vec c_row = vector_load(sp_c, ri, {tn1}, 0);\n"
        "\n"
        "                        vec result = gemm(a_row, c_row, all_mask);\n"
        "\n"
        f"                        vector_store(result, sp_c, ri, {tn1}, 0);\n"
        "                        ri = ri + 1;\n"
        "                    }\n"
        "\n"
        "                    scpad_store(sp_c, c_addr, sdma_ctl_c);\n"
        "                    a_addr = a_addr + a_mstep;\n"
        "                    c_addr = c_addr + c_mstep;\n"
        "                    mi = mi + 1;\n"
        "                }\n"
        "\n"
        "                a_kaddr = a_kaddr + k_step;\n"
        "                w_addr = w_addr + k_step;\n"
        "                ki = ki + 1;\n"
        "            }\n"
        "\n"
        "        ni = ni + 1;\n"
        "    }\n"
        "\n"
        "    atalla_halt();\n"
        "    return 0;\n"
        "}\n"
    )
