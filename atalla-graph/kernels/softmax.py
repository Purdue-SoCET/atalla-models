"""AtallaC softmax: exp(x - max) / sum(exp(x - max)) via 1.0/sum.

``softmax_c_batched``   rows of at most 32 elements: one vector per row.
``softmax_c_rows_wide`` rows of 33 to 1024 elements: each row is ``nv`` vectors of
                        32 lanes in one scratchpad tile (row max, then exp and
                        sum, then scale; three passes over the tile).
"""

import math
from .common import ADDR_TABLE, TILE, sdma_ctl_expr, runtime_kernels
from .source import read_kernel


def softmax_c_batched(num_rows: int, row_len: int) -> str:
    """Softmax independently along each of ``num_rows`` rows of ``row_len`` elements (row-major)."""
    if row_len > 32:
        raise ValueError("softmax_c_batched requires row_len <= 32")
    if runtime_kernels():
        # Standalone softmax.c: rows, row bytes, SDMA word and mask come from
        # common.softmax_params; the same source serves softmax_c.
        return read_kernel("softmax.c")
    width = row_len
    w_m1 = width - 1
    mask_val = -1 if width == 32 else (1 << width) - 1
    sdma_s = sdma_ctl_expr("sdma_ctl", 0, 1, width, width)
    stride_b = row_len * 2

    return (
        "int main() {\n"
        f"    int* cfg = (int*){ADDR_TABLE};\n"
        "    int IN_GMEM = *(cfg + 0);\n"
        "    int dummy = *(cfg + 1);\n"
        "\n"
        "    int sp = 0;\n"
        f"    int mask_val = {mask_val};\n"
        f"{sdma_s}"
        "\n"
        f"    int batch = 0;\n"
        f"    while (batch < {num_rows}) {{\n"
        f"        int row_base = IN_GMEM + batch * {stride_b};\n"
        "        scpad_load(sp, row_base, sdma_ctl);\n"
        "\n"
        f"        vec v = vector_load(sp, 0, {w_m1}, 0);\n"
        '        vec vmax = vec_op_masked("RMAX", v, 0.0, mask_val);\n'
        '        vec shifted = vec_op_masked("-", v, vmax, mask_val);\n'
        '        vec exp_v = vec_op_masked("EXP", shifted, 0.0, mask_val);\n'
        '        vec sum_v = vec_op_masked("RSUM", exp_v, 0.0, mask_val);\n'
        "\n"
        "        float sum_f = sum_v[0];\n"
        "        float inv_sum = 1.0 / sum_f;\n"
        '        vec result = vec_op_masked("*", exp_v, inv_sum, mask_val);\n'
        "\n"
        f"        vector_store(result, sp, 0, {w_m1}, 0);\n"
        "        scpad_store(sp, row_base, sdma_ctl);\n"
        "\n"
        "        batch = batch + 1;\n"
        "    }\n"
        "\n"
        "    atalla_halt();\n"
        "    return 0;\n"
        "}\n"
    )


SOFTMAX_WIDE_MAX_ROW = 32 * TILE  # one row must fit one 32-row scratchpad tile
# Row padding written by the emitter for row_len % 32 != 0: exp(pad - max) == 0.
SOFTMAX_PAD_VALUE = -1.0e30


def softmax_wide_vectors(row_len: int) -> int:
    """Vectors (scratchpad rows of 32 lanes) one logical row of ``row_len`` occupies."""
    return int(math.ceil(row_len / TILE))


def softmax_c_rows_wide(num_rows: int, row_len: int) -> str:
    """Row softmax for ``32 < row_len <= 1024``.

    DRAM layout (written by ``emit_softmax``): ``num_rows`` rows, each padded to
    ``nv * 32`` BF16 with ``SOFTMAX_PAD_VALUE`` (``nv = ceil(row_len / 32)``), in
    place.  Per row: one SDMA load of ``nv x 32``; the row maximum is the running
    maximum of the per-vector ``RMAX`` broadcasts (mask + merge, as in the maxpool
    kernel); ``exp(x - max)`` is written back to the scratchpad while the
    per-vector ``RSUM`` values are added in a scalar; the last pass multiplies by
    ``1 / sum``; one SDMA store.  The row stride is added from a register (no
    large ``addi_s`` immediate).
    """
    if row_len <= TILE:
        raise ValueError("softmax_c_rows_wide is for row_len > 32; use softmax_c_batched")
    if row_len > SOFTMAX_WIDE_MAX_ROW:
        raise ValueError(f"softmax_c_rows_wide requires row_len <= {SOFTMAX_WIDE_MAX_ROW}")
    nv = softmax_wide_vectors(row_len)
    sdma_s = sdma_ctl_expr("sdma_ctl", 0, nv, TILE, TILE)
    row_bytes = nv * TILE * 2
    return (
        "int main() {\n"
        f"    int* cfg = (int*){ADDR_TABLE};\n"
        "    int IN_GMEM = *(cfg + 0);\n"
        "    int dummy = *(cfg + 1);\n"
        "\n"
        "    int sp = 0;\n"
        "    int all_mask = -1;\n"
        f"    int row_bytes = {row_bytes};\n"
        f"{sdma_s}"
        "\n"
        "    int row_base = IN_GMEM;\n"
        "    scpad_load(sp, row_base, sdma_ctl);\n"
        "    vec zero_vec = vector_load(sp, 0, 31, 0);\n"
        '    zero_vec = vec_op_masked("*", zero_vec, 0.0, all_mask);\n'
        "\n"
        "    int batch = 0;\n"
        f"    while (batch < {num_rows}) {{\n"
        "        scpad_load(sp, row_base, sdma_ctl);\n"
        "\n"
        "        vec v0 = vector_load(sp, 0, 31, 0);\n"
        '        vec vmax = vec_op_masked("RMAX", v0, 0.0, all_mask);\n'
        "        int j = 1;\n"
        f"        while (j < {nv}) {{\n"
        "            vec vj = vector_load(sp, j, 31, 0);\n"
        '            vec mj = vec_op_masked("RMAX", vj, 0.0, all_mask);\n'
        '            int gt = make_mask(">", mj, vmax, all_mask);\n'
        '            vmax = vec_op_masked("+", zero_vec, mj, gt);\n'
        "            j = j + 1;\n"
        "        }\n"
        "\n"
        "        float sum_f = 0.0;\n"
        "        j = 0;\n"
        f"        while (j < {nv}) {{\n"
        "            vec xj = vector_load(sp, j, 31, 0);\n"
        '            vec shifted = vec_op_masked("-", xj, vmax, all_mask);\n'
        '            vec exp_v = vec_op_masked("EXP", shifted, 0.0, all_mask);\n'
        "            vector_store(exp_v, sp, j, 31, 0);\n"
        '            vec sum_v = vec_op_masked("RSUM", exp_v, 0.0, all_mask);\n'
        "            sum_f = sum_f + sum_v[0];\n"
        "            j = j + 1;\n"
        "        }\n"
        "        float inv_sum = 1.0 / sum_f;\n"
        "\n"
        "        j = 0;\n"
        f"        while (j < {nv}) {{\n"
        "            vec ej = vector_load(sp, j, 31, 0);\n"
        '            vec result = vec_op_masked("*", ej, inv_sum, all_mask);\n'
        "            vector_store(result, sp, j, 31, 0);\n"
        "            j = j + 1;\n"
        "        }\n"
        "\n"
        "        scpad_store(sp, row_base, sdma_ctl);\n"
        "        row_base = row_base + row_bytes;\n"
        "        batch = batch + 1;\n"
        "    }\n"
        "\n"
        "    atalla_halt();\n"
        "    return 0;\n"
        "}\n"
    )


def softmax_c(length: int) -> str:
    """Single 1D softmax of ``length`` elements; uses vector tiling when length > 32."""
    if runtime_kernels():
        return read_kernel("softmax.c")
    if length <= 32:
        return softmax_c_batched(1, length)
    width = min(length, 32)
    rows = math.ceil(length / 32)
    w_m1 = width - 1
    mask_val = -1 if width == 32 else (1 << width) - 1
    sdma_s = sdma_ctl_expr("sdma_ctl", 0, rows, width, width)

    return (
        "int main() {\n"
        f"    int* cfg = (int*){ADDR_TABLE};\n"
        "    int IN_GMEM = *(cfg + 0);\n"
        "    int dummy = *(cfg + 1);\n"
        "\n"
        "    int sp = 0;\n"
        f"    int mask_val = {mask_val};\n"
        "    int ncols = 1;\n"
        f"{sdma_s}"
        "\n"
        "    scpad_load(sp, IN_GMEM, sdma_ctl);\n"
        "\n"
        "    int row = 0;\n"
        f"    while (row < {rows}) {{\n"
        f"        vec v = vector_load(sp, row, {w_m1}, 0);\n"
        "\n"
        '        vec vmax = vec_op_masked("RMAX", v, 0.0, mask_val);\n'
        '        vec shifted = vec_op_masked("-", v, vmax, mask_val);\n'
        '        vec exp_v = vec_op_masked("EXP", shifted, 0.0, mask_val);\n'
        '        vec sum_v = vec_op_masked("RSUM", exp_v, 0.0, mask_val);\n'
        "\n"
        "        float sum_f = sum_v[0];\n"
        "        float inv_sum = 1.0 / sum_f;\n"
        '        vec result = vec_op_masked("*", exp_v, inv_sum, mask_val);\n'
        "\n"
        f"        vector_store(result, sp, row, {w_m1}, 0);\n"
        "        row = row + 1;\n"
        "    }\n"
        "\n"
        "    scpad_store(sp, IN_GMEM, sdma_ctl);\n"
        "\n"
        "    atalla_halt();\n"
        "    return 0;\n"
        "}\n"
    )
