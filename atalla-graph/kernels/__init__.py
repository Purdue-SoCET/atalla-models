"""AtallaC kernel generators.

Each module exposes a function that returns AtallaC source code.  The C is
compiled by ppci into Atalla assembly and then encoded into .in files for the
functional simulator.

``ATALLA_KERNEL_SOURCE`` (``common.kernel_source``) selects what the
shape-taking generators return: ``generated`` (default) builds parameterised
source per shape; ``runtime`` returns the sibling standalone .c source, which
reads its shapes from config memory.
"""

from .common import (ADDR_TABLE, TILE, sdma_ctl_val, sdma_ctl_expr,
                     KERNEL_SOURCE_ENV, KERNEL_SOURCES, kernel_source, runtime_kernels)
from .gemm import gemm_c
from .relu import relu_c
from .softmax import (softmax_c, softmax_c_batched, softmax_c_rows_wide,
                      softmax_wide_vectors, SOFTMAX_WIDE_MAX_ROW, SOFTMAX_PAD_VALUE)
from .maxpool import maxpool_c, maxpool_tiling
from .add import add_c
from .mul import mul_c
from .layernorm import layernorm_c
from .threshold_backward import threshold_backward_c
from .sum_dim import sum_dim_c
from .mse_loss import mse_loss_c
from .mse_loss_backward import mse_loss_backward_c
from .avgpool import avgpool_c
from .gelu import gelu_c
from .batchnorm import batchnorm_c
from .upsample import upsample_c
from .training import TRAINING_OPS, TRAINING_HELPERS, EXP_HELPER, check_training, training_body
