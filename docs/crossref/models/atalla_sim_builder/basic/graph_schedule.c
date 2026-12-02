#include "kernels/kernels.h"

static TileDesc32 tensor_x_tiles[1] = {
    { .base_addr = 0x00080000u }
};

static GlobalTile tensor_x_gt = {
    .rank = 2,
    .shape = {1, 32, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 1, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_x_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_x_ref = &tensor_x_gt;

static TileDesc32 tensor_weights_0_tiles[1] = {
    { .base_addr = 0x00080800u }
};

static GlobalTile tensor_weights_0_gt = {
    .rank = 2,
    .shape = {32, 32, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 1, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_weights_0_tiles,
    .storage_layout = 1,
    .gather_addr = 0u,
};
static GlobalTile *tensor_weights_0_ref = &tensor_weights_0_gt;

static TileDesc32 tensor_biases_0_tiles[1] = {
    { .base_addr = 0x00081000u }
};

static GlobalTile tensor_biases_0_gt = {
    .rank = 1,
    .shape = {32, 0, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 0, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_biases_0_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_biases_0_ref = &tensor_biases_0_gt;

static TileDesc32 tensor_matmul_tiles[1] = {
    { .base_addr = 0x00081800u }
};

static GlobalTile tensor_matmul_gt = {
    .rank = 2,
    .shape = {1, 32, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 1, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_matmul_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_matmul_ref = &tensor_matmul_gt;

static TileDesc32 tensor_add_tiles[1] = {
    { .base_addr = 0x00082000u }
};

static GlobalTile tensor_add_gt = {
    .rank = 2,
    .shape = {1, 32, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 1, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_add_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_add_ref = &tensor_add_gt;

static TileDesc32 tensor_relu_tiles[1] = {
    { .base_addr = 0x00082800u }
};

static GlobalTile tensor_relu_gt = {
    .rank = 2,
    .shape = {1, 32, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 1, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_relu_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_relu_ref = &tensor_relu_gt;

static TileDesc32 tensor_weights_1_tiles[1] = {
    { .base_addr = 0x00083000u }
};

static GlobalTile tensor_weights_1_gt = {
    .rank = 2,
    .shape = {32, 32, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 1, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_weights_1_tiles,
    .storage_layout = 1,
    .gather_addr = 0u,
};
static GlobalTile *tensor_weights_1_ref = &tensor_weights_1_gt;

static TileDesc32 tensor_biases_1_tiles[1] = {
    { .base_addr = 0x00083800u }
};

static GlobalTile tensor_biases_1_gt = {
    .rank = 1,
    .shape = {32, 0, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 0, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_biases_1_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_biases_1_ref = &tensor_biases_1_gt;

static TileDesc32 tensor_matmul_1_tiles[1] = {
    { .base_addr = 0x00084000u }
};

static GlobalTile tensor_matmul_1_gt = {
    .rank = 2,
    .shape = {1, 32, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 1, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_matmul_1_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_matmul_1_ref = &tensor_matmul_1_gt;

static TileDesc32 tensor_add_1_tiles[1] = {
    { .base_addr = 0x00084800u }
};

static GlobalTile tensor_add_1_gt = {
    .rank = 2,
    .shape = {1, 32, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 1, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_add_1_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_add_1_ref = &tensor_add_1_gt;

static TileDesc32 tensor_relu_1_tiles[1] = {
    { .base_addr = 0x00085000u }
};

static GlobalTile tensor_relu_1_gt = {
    .rank = 2,
    .shape = {1, 32, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 1, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_relu_1_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_relu_1_ref = &tensor_relu_1_gt;

static TileDesc32 tensor_add_2_tiles[1] = {
    { .base_addr = 0x00086000u }
};

static GlobalTile tensor_add_2_gt = {
    .rank = 2,
    .shape = {1, 32, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 1, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_add_2_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_add_2_ref = &tensor_add_2_gt;

static TileDesc32 tensor_output_weight_tiles[1] = {
    { .base_addr = 0x00086800u }
};

static GlobalTile tensor_output_weight_gt = {
    .rank = 2,
    .shape = {32, 32, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 1, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_output_weight_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_output_weight_ref = &tensor_output_weight_gt;

static TileDesc32 tensor_transpose_tiles[1] = {
    { .base_addr = 0x00087000u }
};

static GlobalTile tensor_transpose_gt = {
    .rank = 2,
    .shape = {32, 32, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 1, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_transpose_tiles,
    .storage_layout = 1,
    .gather_addr = 0u,
};
static GlobalTile *tensor_transpose_ref = &tensor_transpose_gt;

static TileDesc32 tensor_matmul_2_tiles[1] = {
    { .base_addr = 0x00087800u }
};

static GlobalTile tensor_matmul_2_gt = {
    .rank = 2,
    .shape = {1, 32, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 1, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_matmul_2_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_matmul_2_ref = &tensor_matmul_2_gt;

static TileDesc32 tensor_output_bias_tiles[1] = {
    { .base_addr = 0x00088000u }
};

static GlobalTile tensor_output_bias_gt = {
    .rank = 1,
    .shape = {32, 0, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 0, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_output_bias_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_output_bias_ref = &tensor_output_bias_gt;

static TileDesc32 tensor_add_3_tiles[1] = {
    { .base_addr = 0x00088800u }
};

static GlobalTile tensor_add_3_gt = {
    .rank = 2,
    .shape = {1, 32, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 1, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_add_3_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_add_3_ref = &tensor_add_3_gt;

int run_graph(void) {
    if (matmul_kernel((GlobalTile *)&tensor_x_ref, (GlobalTile *)&tensor_weights_0_ref, (GlobalTile *)&tensor_matmul_ref) != 0) return -1;
    if (add_kernel((GlobalTile *)&tensor_matmul_ref, (GlobalTile *)&tensor_biases_0_ref, (GlobalTile *)&tensor_add_ref, 1065353216) != 0) return -1;
    if (relu_kernel((GlobalTile *)&tensor_add_ref, (GlobalTile *)&tensor_relu_ref, NULL) != 0) return -1;
    if (matmul_kernel((GlobalTile *)&tensor_relu_ref, (GlobalTile *)&tensor_weights_1_ref, (GlobalTile *)&tensor_matmul_1_ref) != 0) return -1;
    if (add_kernel((GlobalTile *)&tensor_matmul_1_ref, (GlobalTile *)&tensor_biases_1_ref, (GlobalTile *)&tensor_add_1_ref, 1065353216) != 0) return -1;
    if (relu_kernel((GlobalTile *)&tensor_add_1_ref, (GlobalTile *)&tensor_relu_1_ref, NULL) != 0) return -1;
    if (add_kernel((GlobalTile *)&tensor_relu_1_ref, (GlobalTile *)&tensor_relu_ref, (GlobalTile *)&tensor_add_2_ref, 1056964608) != 0) return -1;
    if (matmul_kernel((GlobalTile *)&tensor_add_2_ref, (GlobalTile *)&tensor_transpose_ref, (GlobalTile *)&tensor_matmul_2_ref) != 0) return -1;
    if (add_kernel((GlobalTile *)&tensor_matmul_2_ref, (GlobalTile *)&tensor_output_bias_ref, (GlobalTile *)&tensor_add_3_ref, 1065353216) != 0) return -1;
    return 0;
}
