#include "kernels/kernels.h"

static TileDesc32 tensor_x_tiles[3] = {
    { .base_addr = 0x00080000u },
    { .base_addr = 0x00080800u },
    { .base_addr = 0x00081000u }
};

static GlobalTile tensor_x_gt = {
    .rank = 4,
    .shape = {1, 3, 32, 32, 0, 0, 0, 0},
    .tiles_per_dim = {1, 3, 1, 1, 0, 0, 0, 0},
    .count = 3,
    .tiles = tensor_x_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_x_ref = &tensor_x_gt;

static TileDesc32 tensor_conv1_weight_tiles[1] = {
    { .base_addr = 0x00081800u }
};

static GlobalTile tensor_conv1_weight_gt = {
    .rank = 4,
    .shape = {1, 3, 3, 3, 0, 0, 0, 0},
    .tiles_per_dim = {1, 3, 1, 1, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_conv1_weight_tiles,
    .storage_layout = 2,
    .gather_addr = 0u,
};
static GlobalTile *tensor_conv1_weight_ref = &tensor_conv1_weight_gt;

static TileDesc32 tensor_conv1_bias_tiles[1] = {
    { .base_addr = 0x00082000u }
};

static GlobalTile tensor_conv1_bias_gt = {
    .rank = 1,
    .shape = {1, 0, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 0, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_conv1_bias_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_conv1_bias_ref = &tensor_conv1_bias_gt;

static TileDesc32 tensor_conv2d_tiles[1] = {
    { .base_addr = 0x00082800u }
};

static GlobalTile tensor_conv2d_gt = {
    .rank = 4,
    .shape = {1, 1, 32, 32, 0, 0, 0, 0},
    .tiles_per_dim = {1, 1, 1, 1, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_conv2d_tiles,
    .storage_layout = 0,
    .gather_addr = 669696u,
};
static GlobalTile *tensor_conv2d_ref = &tensor_conv2d_gt;

static TileDesc32 tensor_relu_tiles[1] = {
    { .base_addr = 0x00083000u }
};

static GlobalTile tensor_relu_gt = {
    .rank = 4,
    .shape = {1, 1, 32, 32, 0, 0, 0, 0},
    .tiles_per_dim = {1, 1, 1, 1, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_relu_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_relu_ref = &tensor_relu_gt;

static TileDesc32 tensor_pool_tiles[1] = {
    { .base_addr = 0x00083800u }
};

static GlobalTile tensor_pool_gt = {
    .rank = 4,
    .shape = {1, 1, 16, 16, 0, 0, 0, 0},
    .tiles_per_dim = {1, 1, 1, 1, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_pool_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_pool_ref = &tensor_pool_gt;

static TileDesc32 tensor_conv2_weight_tiles[1] = {
    { .base_addr = 0x00084000u }
};

static GlobalTile tensor_conv2_weight_gt = {
    .rank = 4,
    .shape = {1, 1, 3, 3, 0, 0, 0, 0},
    .tiles_per_dim = {1, 1, 1, 1, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_conv2_weight_tiles,
    .storage_layout = 2,
    .gather_addr = 0u,
};
static GlobalTile *tensor_conv2_weight_ref = &tensor_conv2_weight_gt;

static TileDesc32 tensor_conv2_bias_tiles[1] = {
    { .base_addr = 0x00084800u }
};

static GlobalTile tensor_conv2_bias_gt = {
    .rank = 1,
    .shape = {1, 0, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 0, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_conv2_bias_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_conv2_bias_ref = &tensor_conv2_bias_gt;

static TileDesc32 tensor_conv2d_1_tiles[1] = {
    { .base_addr = 0x00085000u }
};

static GlobalTile tensor_conv2d_1_gt = {
    .rank = 4,
    .shape = {1, 1, 16, 16, 0, 0, 0, 0},
    .tiles_per_dim = {1, 1, 1, 1, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_conv2d_1_tiles,
    .storage_layout = 0,
    .gather_addr = 800768u,
};
static GlobalTile *tensor_conv2d_1_ref = &tensor_conv2d_1_gt;

static TileDesc32 tensor_relu_1_tiles[1] = {
    { .base_addr = 0x00085800u }
};

static GlobalTile tensor_relu_1_gt = {
    .rank = 4,
    .shape = {1, 1, 16, 16, 0, 0, 0, 0},
    .tiles_per_dim = {1, 1, 1, 1, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_relu_1_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_relu_1_ref = &tensor_relu_1_gt;

static TileDesc32 tensor_pool_1_tiles[1] = {
    { .base_addr = 0x00086000u }
};

static GlobalTile tensor_pool_1_gt = {
    .rank = 4,
    .shape = {1, 1, 8, 8, 0, 0, 0, 0},
    .tiles_per_dim = {1, 1, 1, 1, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_pool_1_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_pool_1_ref = &tensor_pool_1_gt;

static TileDesc32 tensor_conv3_weight_tiles[1] = {
    { .base_addr = 0x00086800u }
};

static GlobalTile tensor_conv3_weight_gt = {
    .rank = 4,
    .shape = {3, 1, 3, 3, 0, 0, 0, 0},
    .tiles_per_dim = {3, 1, 1, 1, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_conv3_weight_tiles,
    .storage_layout = 2,
    .gather_addr = 0u,
};
static GlobalTile *tensor_conv3_weight_ref = &tensor_conv3_weight_gt;

static TileDesc32 tensor_conv3_bias_tiles[1] = {
    { .base_addr = 0x00087000u }
};

static GlobalTile tensor_conv3_bias_gt = {
    .rank = 1,
    .shape = {3, 0, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 0, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_conv3_bias_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_conv3_bias_ref = &tensor_conv3_bias_gt;

static TileDesc32 tensor_conv2d_2_tiles[3] = {
    { .base_addr = 0x00087800u },
    { .base_addr = 0x00088000u },
    { .base_addr = 0x00088800u }
};

static GlobalTile tensor_conv2d_2_gt = {
    .rank = 4,
    .shape = {1, 3, 8, 8, 0, 0, 0, 0},
    .tiles_per_dim = {1, 3, 1, 1, 0, 0, 0, 0},
    .count = 3,
    .tiles = tensor_conv2d_2_tiles,
    .storage_layout = 0,
    .gather_addr = 833536u,
};
static GlobalTile *tensor_conv2d_2_ref = &tensor_conv2d_2_gt;

static TileDesc32 tensor_relu_2_tiles[3] = {
    { .base_addr = 0x00089000u },
    { .base_addr = 0x00089800u },
    { .base_addr = 0x0008A000u }
};

static GlobalTile tensor_relu_2_gt = {
    .rank = 4,
    .shape = {1, 3, 8, 8, 0, 0, 0, 0},
    .tiles_per_dim = {1, 3, 1, 1, 0, 0, 0, 0},
    .count = 3,
    .tiles = tensor_relu_2_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_relu_2_ref = &tensor_relu_2_gt;

static TileDesc32 tensor_conv4_weight_tiles[1] = {
    { .base_addr = 0x0008A800u }
};

static GlobalTile tensor_conv4_weight_gt = {
    .rank = 4,
    .shape = {2, 3, 3, 3, 0, 0, 0, 0},
    .tiles_per_dim = {2, 3, 1, 1, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_conv4_weight_tiles,
    .storage_layout = 2,
    .gather_addr = 0u,
};
static GlobalTile *tensor_conv4_weight_ref = &tensor_conv4_weight_gt;

static TileDesc32 tensor_conv4_bias_tiles[1] = {
    { .base_addr = 0x0008B000u }
};

static GlobalTile tensor_conv4_bias_gt = {
    .rank = 1,
    .shape = {2, 0, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 0, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_conv4_bias_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_conv4_bias_ref = &tensor_conv4_bias_gt;

static TileDesc32 tensor_conv2d_3_tiles[2] = {
    { .base_addr = 0x0008B800u },
    { .base_addr = 0x0008C000u }
};

static GlobalTile tensor_conv2d_3_gt = {
    .rank = 4,
    .shape = {1, 2, 8, 8, 0, 0, 0, 0},
    .tiles_per_dim = {1, 2, 1, 1, 0, 0, 0, 0},
    .count = 2,
    .tiles = tensor_conv2d_3_tiles,
    .storage_layout = 0,
    .gather_addr = 841728u,
};
static GlobalTile *tensor_conv2d_3_ref = &tensor_conv2d_3_gt;

static TileDesc32 tensor_relu_3_tiles[2] = {
    { .base_addr = 0x0008C800u },
    { .base_addr = 0x0008D000u }
};

static GlobalTile tensor_relu_3_gt = {
    .rank = 4,
    .shape = {1, 2, 8, 8, 0, 0, 0, 0},
    .tiles_per_dim = {1, 2, 1, 1, 0, 0, 0, 0},
    .count = 2,
    .tiles = tensor_relu_3_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_relu_3_ref = &tensor_relu_3_gt;

static TileDesc32 tensor_conv5_weight_tiles[1] = {
    { .base_addr = 0x0008D800u }
};

static GlobalTile tensor_conv5_weight_gt = {
    .rank = 4,
    .shape = {2, 2, 3, 3, 0, 0, 0, 0},
    .tiles_per_dim = {2, 2, 1, 1, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_conv5_weight_tiles,
    .storage_layout = 2,
    .gather_addr = 0u,
};
static GlobalTile *tensor_conv5_weight_ref = &tensor_conv5_weight_gt;

static TileDesc32 tensor_conv5_bias_tiles[1] = {
    { .base_addr = 0x0008E000u }
};

static GlobalTile tensor_conv5_bias_gt = {
    .rank = 1,
    .shape = {2, 0, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 0, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_conv5_bias_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_conv5_bias_ref = &tensor_conv5_bias_gt;

static TileDesc32 tensor_conv2d_4_tiles[2] = {
    { .base_addr = 0x0008E800u },
    { .base_addr = 0x0008F000u }
};

static GlobalTile tensor_conv2d_4_gt = {
    .rank = 4,
    .shape = {1, 2, 8, 8, 0, 0, 0, 0},
    .tiles_per_dim = {1, 2, 1, 1, 0, 0, 0, 0},
    .count = 2,
    .tiles = tensor_conv2d_4_tiles,
    .storage_layout = 0,
    .gather_addr = 849920u,
};
static GlobalTile *tensor_conv2d_4_ref = &tensor_conv2d_4_gt;

static TileDesc32 tensor_relu_4_tiles[2] = {
    { .base_addr = 0x0008F800u },
    { .base_addr = 0x00090000u }
};

static GlobalTile tensor_relu_4_gt = {
    .rank = 4,
    .shape = {1, 2, 8, 8, 0, 0, 0, 0},
    .tiles_per_dim = {1, 2, 1, 1, 0, 0, 0, 0},
    .count = 2,
    .tiles = tensor_relu_4_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_relu_4_ref = &tensor_relu_4_gt;

static TileDesc32 tensor_pool_2_tiles[2] = {
    { .base_addr = 0x00090800u },
    { .base_addr = 0x00091000u }
};

static GlobalTile tensor_pool_2_gt = {
    .rank = 4,
    .shape = {1, 2, 4, 4, 0, 0, 0, 0},
    .tiles_per_dim = {1, 2, 1, 1, 0, 0, 0, 0},
    .count = 2,
    .tiles = tensor_pool_2_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_pool_2_ref = &tensor_pool_2_gt;

static TileDesc32 tensor_flatten_tiles[1] = {
    { .base_addr = 0x00091800u }
};

static GlobalTile tensor_flatten_gt = {
    .rank = 2,
    .shape = {1, 32, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 1, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_flatten_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_flatten_ref = &tensor_flatten_gt;

static TileDesc32 tensor_fc1_weight_tiles[2] = {
    { .base_addr = 0x00092000u },
    { .base_addr = 0x00092800u }
};

static GlobalTile tensor_fc1_weight_gt = {
    .rank = 2,
    .shape = {40, 32, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {2, 1, 0, 0, 0, 0, 0, 0},
    .count = 2,
    .tiles = tensor_fc1_weight_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_fc1_weight_ref = &tensor_fc1_weight_gt;

static TileDesc32 tensor_transpose_tiles[2] = {
    { .base_addr = 0x00093000u },
    { .base_addr = 0x00093800u }
};

static GlobalTile tensor_transpose_gt = {
    .rank = 2,
    .shape = {32, 40, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 2, 0, 0, 0, 0, 0, 0},
    .count = 2,
    .tiles = tensor_transpose_tiles,
    .storage_layout = 1,
    .gather_addr = 0u,
};
static GlobalTile *tensor_transpose_ref = &tensor_transpose_gt;

static TileDesc32 tensor_matmul_tiles[2] = {
    { .base_addr = 0x00094000u },
    { .base_addr = 0x00094800u }
};

static GlobalTile tensor_matmul_gt = {
    .rank = 2,
    .shape = {1, 40, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 2, 0, 0, 0, 0, 0, 0},
    .count = 2,
    .tiles = tensor_matmul_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_matmul_ref = &tensor_matmul_gt;

static TileDesc32 tensor_fc1_bias_tiles[2] = {
    { .base_addr = 0x00095000u },
    { .base_addr = 0x00095800u }
};

static GlobalTile tensor_fc1_bias_gt = {
    .rank = 1,
    .shape = {40, 0, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {2, 0, 0, 0, 0, 0, 0, 0},
    .count = 2,
    .tiles = tensor_fc1_bias_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_fc1_bias_ref = &tensor_fc1_bias_gt;

static TileDesc32 tensor_add_tiles[2] = {
    { .base_addr = 0x00096000u },
    { .base_addr = 0x00096800u }
};

static GlobalTile tensor_add_gt = {
    .rank = 2,
    .shape = {1, 40, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 2, 0, 0, 0, 0, 0, 0},
    .count = 2,
    .tiles = tensor_add_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_add_ref = &tensor_add_gt;

static TileDesc32 tensor_relu_5_tiles[2] = {
    { .base_addr = 0x00097000u },
    { .base_addr = 0x00097800u }
};

static GlobalTile tensor_relu_5_gt = {
    .rank = 2,
    .shape = {1, 40, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 2, 0, 0, 0, 0, 0, 0},
    .count = 2,
    .tiles = tensor_relu_5_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_relu_5_ref = &tensor_relu_5_gt;

static TileDesc32 tensor_fc2_weight_tiles[4] = {
    { .base_addr = 0x00098000u },
    { .base_addr = 0x00098800u },
    { .base_addr = 0x00099000u },
    { .base_addr = 0x00099800u }
};

static GlobalTile tensor_fc2_weight_gt = {
    .rank = 2,
    .shape = {40, 40, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {2, 2, 0, 0, 0, 0, 0, 0},
    .count = 4,
    .tiles = tensor_fc2_weight_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_fc2_weight_ref = &tensor_fc2_weight_gt;

static TileDesc32 tensor_transpose_1_tiles[4] = {
    { .base_addr = 0x0009A000u },
    { .base_addr = 0x0009A800u },
    { .base_addr = 0x0009B000u },
    { .base_addr = 0x0009B800u }
};

static GlobalTile tensor_transpose_1_gt = {
    .rank = 2,
    .shape = {40, 40, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {2, 2, 0, 0, 0, 0, 0, 0},
    .count = 4,
    .tiles = tensor_transpose_1_tiles,
    .storage_layout = 1,
    .gather_addr = 0u,
};
static GlobalTile *tensor_transpose_1_ref = &tensor_transpose_1_gt;

static TileDesc32 tensor_matmul_1_tiles[2] = {
    { .base_addr = 0x0009C000u },
    { .base_addr = 0x0009C800u }
};

static GlobalTile tensor_matmul_1_gt = {
    .rank = 2,
    .shape = {1, 40, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 2, 0, 0, 0, 0, 0, 0},
    .count = 2,
    .tiles = tensor_matmul_1_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_matmul_1_ref = &tensor_matmul_1_gt;

static TileDesc32 tensor_fc2_bias_tiles[2] = {
    { .base_addr = 0x0009D000u },
    { .base_addr = 0x0009D800u }
};

static GlobalTile tensor_fc2_bias_gt = {
    .rank = 1,
    .shape = {40, 0, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {2, 0, 0, 0, 0, 0, 0, 0},
    .count = 2,
    .tiles = tensor_fc2_bias_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_fc2_bias_ref = &tensor_fc2_bias_gt;

static TileDesc32 tensor_add_1_tiles[2] = {
    { .base_addr = 0x0009E000u },
    { .base_addr = 0x0009E800u }
};

static GlobalTile tensor_add_1_gt = {
    .rank = 2,
    .shape = {1, 40, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 2, 0, 0, 0, 0, 0, 0},
    .count = 2,
    .tiles = tensor_add_1_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_add_1_ref = &tensor_add_1_gt;

static TileDesc32 tensor_relu_6_tiles[2] = {
    { .base_addr = 0x0009F000u },
    { .base_addr = 0x0009F800u }
};

static GlobalTile tensor_relu_6_gt = {
    .rank = 2,
    .shape = {1, 40, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 2, 0, 0, 0, 0, 0, 0},
    .count = 2,
    .tiles = tensor_relu_6_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_relu_6_ref = &tensor_relu_6_gt;

static TileDesc32 tensor_fc3_weight_tiles[2] = {
    { .base_addr = 0x000A0000u },
    { .base_addr = 0x000A0800u }
};

static GlobalTile tensor_fc3_weight_gt = {
    .rank = 2,
    .shape = {10, 40, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 2, 0, 0, 0, 0, 0, 0},
    .count = 2,
    .tiles = tensor_fc3_weight_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_fc3_weight_ref = &tensor_fc3_weight_gt;

static TileDesc32 tensor_transpose_2_tiles[2] = {
    { .base_addr = 0x000A1000u },
    { .base_addr = 0x000A1800u }
};

static GlobalTile tensor_transpose_2_gt = {
    .rank = 2,
    .shape = {40, 10, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {2, 1, 0, 0, 0, 0, 0, 0},
    .count = 2,
    .tiles = tensor_transpose_2_tiles,
    .storage_layout = 1,
    .gather_addr = 0u,
};
static GlobalTile *tensor_transpose_2_ref = &tensor_transpose_2_gt;

static TileDesc32 tensor_matmul_2_tiles[1] = {
    { .base_addr = 0x000A2000u }
};

static GlobalTile tensor_matmul_2_gt = {
    .rank = 2,
    .shape = {1, 10, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 1, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_matmul_2_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_matmul_2_ref = &tensor_matmul_2_gt;

static TileDesc32 tensor_fc3_bias_tiles[1] = {
    { .base_addr = 0x000A2800u }
};

static GlobalTile tensor_fc3_bias_gt = {
    .rank = 1,
    .shape = {10, 0, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 0, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_fc3_bias_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_fc3_bias_ref = &tensor_fc3_bias_gt;

static TileDesc32 tensor_add_2_tiles[1] = {
    { .base_addr = 0x000A3000u }
};

static GlobalTile tensor_add_2_gt = {
    .rank = 2,
    .shape = {1, 10, 0, 0, 0, 0, 0, 0},
    .tiles_per_dim = {1, 1, 0, 0, 0, 0, 0, 0},
    .count = 1,
    .tiles = tensor_add_2_tiles,
    .storage_layout = 0,
    .gather_addr = 0u,
};
static GlobalTile *tensor_add_2_ref = &tensor_add_2_gt;

int run_graph(void) {
    if (conv_kernel((GlobalTile *)&tensor_x_ref, (GlobalTile *)&tensor_conv1_weight_ref, (GlobalTile *)&tensor_conv1_bias_ref, (GlobalTile *)&tensor_conv2d_ref, 1, 1, 1, 1, 1, 1, 1) != 0) return -1;
    if (relu_kernel((GlobalTile *)&tensor_conv2d_ref, (GlobalTile *)&tensor_relu_ref, NULL) != 0) return -1;
    if (maxpool_kernel((GlobalTile *)&tensor_relu_ref, (GlobalTile *)&tensor_pool_ref, 2, 2, 2, 2, 0, 0, 1, 1, 0) != 0) return -1;
    if (conv_kernel((GlobalTile *)&tensor_pool_ref, (GlobalTile *)&tensor_conv2_weight_ref, (GlobalTile *)&tensor_conv2_bias_ref, (GlobalTile *)&tensor_conv2d_1_ref, 1, 1, 1, 1, 1, 1, 1) != 0) return -1;
    if (relu_kernel((GlobalTile *)&tensor_conv2d_1_ref, (GlobalTile *)&tensor_relu_1_ref, NULL) != 0) return -1;
    if (maxpool_kernel((GlobalTile *)&tensor_relu_1_ref, (GlobalTile *)&tensor_pool_1_ref, 2, 2, 2, 2, 0, 0, 1, 1, 0) != 0) return -1;
    if (conv_kernel((GlobalTile *)&tensor_pool_1_ref, (GlobalTile *)&tensor_conv3_weight_ref, (GlobalTile *)&tensor_conv3_bias_ref, (GlobalTile *)&tensor_conv2d_2_ref, 1, 1, 1, 1, 1, 1, 1) != 0) return -1;
    if (relu_kernel((GlobalTile *)&tensor_conv2d_2_ref, (GlobalTile *)&tensor_relu_2_ref, NULL) != 0) return -1;
    if (conv_kernel((GlobalTile *)&tensor_relu_2_ref, (GlobalTile *)&tensor_conv4_weight_ref, (GlobalTile *)&tensor_conv4_bias_ref, (GlobalTile *)&tensor_conv2d_3_ref, 1, 1, 1, 1, 1, 1, 1) != 0) return -1;
    if (relu_kernel((GlobalTile *)&tensor_conv2d_3_ref, (GlobalTile *)&tensor_relu_3_ref, NULL) != 0) return -1;
    if (conv_kernel((GlobalTile *)&tensor_relu_3_ref, (GlobalTile *)&tensor_conv5_weight_ref, (GlobalTile *)&tensor_conv5_bias_ref, (GlobalTile *)&tensor_conv2d_4_ref, 1, 1, 1, 1, 1, 1, 1) != 0) return -1;
    if (relu_kernel((GlobalTile *)&tensor_conv2d_4_ref, (GlobalTile *)&tensor_relu_4_ref, NULL) != 0) return -1;
    if (maxpool_kernel((GlobalTile *)&tensor_relu_4_ref, (GlobalTile *)&tensor_pool_2_ref, 2, 2, 2, 2, 0, 0, 1, 1, 0) != 0) return -1;
    if (flatten_kernel((GlobalTile *)&tensor_pool_2_ref, (GlobalTile *)&tensor_flatten_ref) != 0) return -1;
    if (matmul_kernel((GlobalTile *)&tensor_flatten_ref, (GlobalTile *)&tensor_transpose_ref, (GlobalTile *)&tensor_matmul_ref) != 0) return -1;
    if (add_kernel((GlobalTile *)&tensor_matmul_ref, (GlobalTile *)&tensor_fc1_bias_ref, (GlobalTile *)&tensor_add_ref, 1065353216) != 0) return -1;
    if (relu_kernel((GlobalTile *)&tensor_add_ref, (GlobalTile *)&tensor_relu_5_ref, NULL) != 0) return -1;
    if (matmul_kernel((GlobalTile *)&tensor_relu_5_ref, (GlobalTile *)&tensor_transpose_1_ref, (GlobalTile *)&tensor_matmul_1_ref) != 0) return -1;
    if (add_kernel((GlobalTile *)&tensor_matmul_1_ref, (GlobalTile *)&tensor_fc2_bias_ref, (GlobalTile *)&tensor_add_1_ref, 1065353216) != 0) return -1;
    if (relu_kernel((GlobalTile *)&tensor_add_1_ref, (GlobalTile *)&tensor_relu_6_ref, NULL) != 0) return -1;
    if (matmul_kernel((GlobalTile *)&tensor_relu_6_ref, (GlobalTile *)&tensor_transpose_2_ref, (GlobalTile *)&tensor_matmul_2_ref) != 0) return -1;
    if (add_kernel((GlobalTile *)&tensor_matmul_2_ref, (GlobalTile *)&tensor_fc3_bias_ref, (GlobalTile *)&tensor_add_2_ref, 1065353216) != 0) return -1;
    return 0;
}
