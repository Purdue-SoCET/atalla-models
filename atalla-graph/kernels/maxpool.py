"""AtallaC maxpool kernel: per-channel 2D max pooling, tiled over rows and columns.

Vertical max uses ``make_mask`` + ``vec_op_masked("+", zero_vec, row, gt)``.
  RA must not coalesce ``vd`` with either operand on masked ``add_vv`` (see
  ``interferencegraph``); operand order ``zero + row`` avoids ``vd`` sharing
  the candidate vreg with the running best slot.
Horizontal reduction over the pool window is applied in ``run_graph`` via
``maxpool_post`` (matches PyTorch / NumPy gold). A full on-chip horizontal
path (``RMAX`` + masked scatter, as in ``functional_sim/build_maxpool.py``) is
plausible now that ``mv_stm`` uses the DAG mask vreg in ppci, but the
generated sequence still disagrees with the reference in emulation; keep post
until that is debugged.

Tiling (any H, W; the only hard limit is ``pool <= 32``):
  One scratchpad holds 32 rows x 32 columns. A channel is walked in column
  chunks of up to 32 columns (SDMA ``full_cols = W`` keeps the DRAM row stride)
  and row chunks of up to ``n_out = (32 - pool) // stride + 1`` output rows
  (``(n_out - 1) * stride + pool <= 32`` input rows). The raw output layout is
  unchanged: ``(C, H_out, W)`` BF16, row-major.

Pointer arithmetic uses register operands only. The compiler selects
``addi_s`` / ``muli_s`` for ``reg (+|*) const`` when ``const < 4096``, but the
immediate field is signed 12-bit, so a literal in [2048, 4095] executes as
``const - 4096``. The previous kernel computed ``ch * (H*W*2)``; for a 32x32
channel that is ``muli_s ..., 2048`` == ``* -2048`` and every channel after the
first was read from / written to the wrong address (same bug class as
docs/add_kernel_multitile_fix.md). Byte strides are therefore materialised as
``int`` locals and added with ``add_s``.
"""

from .common import ADDR_TABLE, TILE, sdma_ctl_val, runtime_kernels
from .source import read_kernel


# Largest pool whose window is unrolled; above it the window is a runtime loop
# (the compiler cannot select the unrolled form from pool = 8, see maxpool_c).
UNROLL_MAX_POOL = 4


def maxpool_tiling(H: int, W: int, pool: int, stride: int) -> dict:
    """Row/column chunking used by ``maxpool_c`` (exposed for tests and metrics)."""
    if pool < 1 or stride < 1:
        raise ValueError(f"maxpool: pool={pool} stride={stride} must be >= 1")
    if pool > TILE:
        raise ValueError(
            f"maxpool: pool={pool} > {TILE}: one pooling window must fit in the "
            f"{TILE}-row scratchpad (hardware limit); use the NumPy fallback"
        )
    if H < pool or W < 1:
        raise ValueError(f"maxpool: input {H}x{W} smaller than pool={pool}")
    H_out = (H - pool) // stride + 1
    n_full = (TILE - pool) // stride + 1          # output rows per full row chunk
    row_chunks = H_out // n_full
    row_tail = H_out % n_full
    col_chunks = W // TILE
    col_tail = W % TILE
    return dict(
        H_out=H_out, n_full=n_full, row_chunks=row_chunks, row_tail=row_tail,
        col_chunks=col_chunks, col_tail=col_tail,
        tiles_per_channel=(row_chunks + (1 if row_tail else 0))
        * (col_chunks + (1 if col_tail else 0)),
    )


def maxpool_c(H: int, W: int, C: int, pool: int, stride: int) -> str:
    if runtime_kernels():
        return read_kernel("maxpool.c")
    t = maxpool_tiling(H, W, pool, stride)
    H_out = t["H_out"]
    n_full, row_chunks, row_tail = t["n_full"], t["row_chunks"], t["row_tail"]
    col_chunks, col_tail = t["col_chunks"], t["col_tail"]

    in_ch_bytes = H * W * 2
    out_ch_bytes = H_out * W * 2
    row_in_step = n_full * stride * W * 2
    row_out_step = n_full * W * 2
    col_step = TILE * 2
    zero_w_m1 = min(W, TILE) - 1

    decls = []      # sdma control words, one pair per (rows, cols) tile shape
    uid = [0]

    def block(n_out: int, cw: int, ind: str) -> str:
        """Load one tile, vertical max of ``n_out`` output rows, store it."""
        k = uid[0]
        uid[0] += 1
        n_in = (n_out - 1) * stride + pool
        decls.append(f"    int sdma_in{k} = {sdma_ctl_val(0, n_in, cw, W)};\n")
        decls.append(f"    int sdma_out{k} = {sdma_ctl_val(0, n_out, cw, W)};\n")
        cw_m1 = cw - 1
        s = (
            f"{ind}scpad_load(sp, in_p, sdma_in{k});\n"
            f"{ind}int oh{k} = 0;\n"
            f"{ind}while (oh{k} < {n_out}) {{\n"
            f"{ind}    int in_row{k} = oh{k} * {stride};\n"
            f"{ind}    vec best{k} = vector_load(sp, in_row{k}, {cw_m1}, 0);\n"
        )
        # Small windows are unrolled (no loop overhead; this is the code every
        # registered model runs). Unrolling keeps pool-1 mask values live at
        # once; ppci has no instruction pattern for the resulting mask spill and
        # fails with "Tree MOVMASK[...] not covered" from pool = 8 upwards (and
        # for long unrolled bodies even with a single reused mask). Larger
        # windows therefore use a runtime loop over one reused row index /
        # vector / mask.
        if pool <= UNROLL_MAX_POOL:
            for p in range(1, pool):
                s += (
                    f"{ind}    int r{k}_{p} = in_row{k} + {p};\n"
                    f"{ind}    vec v{k}_{p} = vector_load(sp, r{k}_{p}, {cw_m1}, 0);\n"
                    f'{ind}    int gt{k}_{p} = make_mask(">", v{k}_{p}, best{k}, all_mask);\n'
                    f'{ind}    best{k} = vec_op_masked("+", zero_vec, v{k}_{p}, gt{k}_{p});\n'
                )
        else:
            s += (
                f"{ind}    win_p = 1;\n"
                f"{ind}    while (win_p < {pool}) {{\n"
                f"{ind}        win_r = in_row{k} + win_p;\n"
                f"{ind}        win_v = vector_load(sp, win_r, {cw_m1}, 0);\n"
                f'{ind}        win_gt = make_mask(">", win_v, best{k}, all_mask);\n'
                f'{ind}        best{k} = vec_op_masked("+", zero_vec, win_v, win_gt);\n'
                f"{ind}        win_p = win_p + 1;\n"
                f"{ind}    }}\n"
            )
        s += (
            f"{ind}    vector_store(best{k}, sp, oh{k}, {cw_m1}, 0);\n"
            f"{ind}    oh{k} = oh{k} + 1;\n"
            f"{ind}}}\n"
            f"{ind}scpad_store(sp, out_p, sdma_out{k});\n"
        )
        return s

    def cols(n_out: int, ind: str) -> str:
        """All column chunks of one row chunk (starts at row_in / row_out)."""
        k = uid[0]
        s = f"{ind}in_p = row_in;\n{ind}out_p = row_out;\n"
        if col_chunks > 1 or (col_chunks == 1 and col_tail):
            s += (
                f"{ind}int ck{k} = 0;\n"
                f"{ind}while (ck{k} < {col_chunks}) {{\n"
                + block(n_out, TILE, ind + "    ")
                + f"{ind}    in_p = in_p + col_step;\n"
                f"{ind}    out_p = out_p + col_step;\n"
                f"{ind}    ck{k} = ck{k} + 1;\n"
                f"{ind}}}\n"
            )
        elif col_chunks == 1:
            s += block(n_out, TILE, ind)
        if col_tail:
            s += block(n_out, col_tail, ind)
        return s

    body = ""
    if row_chunks > 1 or (row_chunks == 1 and row_tail):
        body += (
            "        int rk = 0;\n"
            f"        while (rk < {row_chunks}) {{\n"
            + cols(n_full, "            ")
            + "            row_in = row_in + row_in_step;\n"
            "            row_out = row_out + row_out_step;\n"
            "            rk = rk + 1;\n"
            "        }\n"
        )
    elif row_chunks == 1:
        body += cols(n_full, "        ")
    if row_tail:
        body += cols(row_tail, "        ")

    return (
        "int main() {\n"
        f"    int* cfg = (int*){ADDR_TABLE};\n"
        "    int IN_BASE = *(cfg + 0);\n"
        "    int OUT_BASE = *(cfg + 1);\n"
        "\n"
        "    int sp = 0;\n"
        "    int all_mask = -1;\n"
        "    int ncols = 1;\n"
        "    /* Byte strides are locals (register operands): `reg * 2048` or\n"
        "     * `reg + 2048` would select muli_s/addi_s whose signed 12-bit\n"
        "     * immediate wraps to -2048 (see kernels/maxpool.py docstring). */\n"
        f"    int in_ch_bytes = {in_ch_bytes};\n"
        f"    int out_ch_bytes = {out_ch_bytes};\n"
        f"    int row_in_step = {row_in_step};\n"
        f"    int row_out_step = {row_out_step};\n"
        f"    int col_step = {col_step};\n"
        + "".join(decls)
        + "\n"
        f"    vec zero_vec = vector_load(sp, 0, {zero_w_m1}, 0);\n"
        '    zero_vec = vec_op_masked("*", zero_vec, 0.0, all_mask);\n'
        "\n"
        "    int ch_in = IN_BASE;\n"
        "    int ch_out = OUT_BASE;\n"
        "    int row_in = 0;\n"
        "    int row_out = 0;\n"
        "    int in_p = 0;\n"
        "    int out_p = 0;\n"
        + (
            "    int win_p = 0;\n"
            "    int win_r = 0;\n"
            "    int win_gt = 0;\n"
            "    vec win_v = zero_vec;\n"
            if pool > UNROLL_MAX_POOL else ""
        )
        + "    int ch = 0;\n"
        f"    while (ch < {C}) {{\n"
        "        row_in = ch_in;\n"
        "        row_out = ch_out;\n"
        f"{body}"
        "        ch_in = ch_in + in_ch_bytes;\n"
        "        ch_out = ch_out + out_ch_bytes;\n"
        "        ch = ch + 1;\n"
        "    }\n"
        "\n"
        "    atalla_halt();\n"
        "    return 0;\n"
        "}\n"
    )
