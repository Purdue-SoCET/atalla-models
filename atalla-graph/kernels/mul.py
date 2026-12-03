"""AtallaC element-wise multiply: C = A * B (BF16, same layout as add).

With ``ATALLA_KERNEL_SOURCE=runtime`` (kernels/common.py) the generator returns the
standalone runtime-configured ``mul.c`` unchanged; shapes are then supplied by the
emitter through config memory.
"""

import math
from .common import ADDR_TABLE, TILE, sdma_ctl_expr, sdma_ctl_val, runtime_kernels
from .source import read_kernel


def mul_c(total: int, width: int = 32) -> str:
    """Generate AtallaC for element-wise vector multiply."""
    if runtime_kernels():
        return read_kernel("mul.c")
    rows = math.ceil(total / width)
    w_m1 = width - 1
    sp_rows = min(rows, TILE)
    tile_count = math.ceil(rows / sp_rows)
    tile_bytes = sp_rows * width * 2

    sdma_sp0 = sdma_ctl_expr("sdma_ctl_sp0", 0, sp_rows, width, width)
    sdma_sp1 = sdma_ctl_expr("sdma_ctl_sp1", 1, sp_rows, width, width)

    return (
        "int main() {\n"
        f"    int* cfg = (int*){ADDR_TABLE};\n"
        "    int A_GMEM = *(cfg + 0);\n"
        "    int B_GMEM = *(cfg + 1);\n"
        "    int C_GMEM = *(cfg + 2);\n"
        "\n"
        "    int sp = 0;\n"
        "    int all_mask = -1;\n"
        "    int ncols = 1;\n"
        "    /* tile_bytes must be a register operand: the compiler selects\n"
        "     * addi_s for `reg + const` when const < 4096, but the immediate is a\n"
        "     * signed 12-bit field, so `+ 2048` wraps to -2048 (ptr walks backwards\n"
        "     * and the 2nd tile store clobbers the scalar stack). A local int is\n"
        "     * materialised with lui_s/addi_s and then added with add_s. */\n"
        f"    int tile_bytes = {tile_bytes};\n"
        f"{sdma_sp0}"
        f"{sdma_sp1}"
        "\n"
        "    int tile = 0;\n"
        f"    while (tile < {tile_count}) {{\n"
        "        scpad_load(sp, A_GMEM, sdma_ctl_sp0);\n"
        "        scpad_load(sp, B_GMEM, sdma_ctl_sp1);\n"
        "\n"
        "        int row = 0;\n"
        f"        while (row < {sp_rows}) {{\n"
        f"            vec a = vector_load(sp, row, {w_m1}, 0);\n"
        f"            vec b = vector_load(sp, row, {w_m1}, 1);\n"
        '            vec c = vec_op_masked("*", a, b, all_mask);\n'
        f"            vector_store(c, sp, row, {w_m1}, 0);\n"
        "            row = row + 1;\n"
        "        }\n"
        "\n"
        "        scpad_store(sp, C_GMEM, sdma_ctl_sp0);\n"
        "        A_GMEM = A_GMEM + tile_bytes;\n"
        "        B_GMEM = B_GMEM + tile_bytes;\n"
        "        C_GMEM = C_GMEM + tile_bytes;\n"
        "        tile = tile + 1;\n"
        "    }\n"
        "\n"
        "    atalla_halt();\n"
        "    return 0;\n"
        "}\n"
    )
