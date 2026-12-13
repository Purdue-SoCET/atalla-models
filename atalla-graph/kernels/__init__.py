"""AtallaC kernel generators.

Each module exposes a function that returns parameterised AtallaC source code
for a single kernel type. The generated C is compiled by ppci into Atalla
assembly and then encoded into .in files for the functional simulator.
"""

from .common import ADDR_TABLE, TILE, sdma_ctl_val, sdma_ctl_expr
from .gemm import gemm_c, gemm_schedule
from .gemm_packed import gemm_packed_asm
from .eltwise_packed import eltwise_packed_asm
from .layernorm_packed import layernorm_packed_asm, layernorm_packed_supported
from .softmax_packed import softmax_packed_asm
from .rowmap_packed import rowmap_packed_asm
from .maxpool_packed import maxpool_packed_asm
from .attention_packed import sdpa_packed_asm
from .train_packed import pair_packed_asm, sum_dim_packed_asm
from .packer import packed_enabled
from .relu import relu_c
from .softmax import softmax_c, softmax_c_batched
from .maxpool import maxpool_c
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
