"""Runtime configuration ABI shared by Python emitters and standalone C kernels.

Dictionary keys are byte offsets from ADDR_TABLE. Integer values are u32
words, floats are IEEE FP32 words. Configuration never contains C source.
"""
import math
import os

ADDR_TABLE = 60
TILE = 32


# Which C source the shape-taking generators (add_c, mul_c, relu_c, gemm_c,
# softmax_c*, maxpool_c, layernorm_c) return, and which emitter contract
# codegen/c_emitter.py pairs with it:
#   generated (default)  Python builds the C per shape, dimensions are literals in
#                        the source (close/fa26-final; GEMM schedules, wide softmax,
#                        tiled maxpool, single-program schedule mode).
#   runtime              the sibling standalone .c file is returned unchanged and the
#                        dimensions are read from config memory at ADDR_TABLE
#                        (atalla-linalg-kernels; see the *_params helpers below).
KERNEL_SOURCE_ENV = "ATALLA_KERNEL_SOURCE"
KERNEL_SOURCES = ("generated", "runtime")


def kernel_source() -> str:
    """``generated`` (default) or ``runtime``; read from the environment on every call."""
    v = os.environ.get(KERNEL_SOURCE_ENV, "").strip().lower() or "generated"
    if v not in KERNEL_SOURCES:
        raise ValueError(f"{KERNEL_SOURCE_ENV}={v!r}: expected one of {', '.join(KERNEL_SOURCES)}")
    return v


def runtime_kernels() -> bool:
    return kernel_source() == "runtime"


def sdma_ctl_val(sid: int, num_rows: int, num_cols: int, full_cols: int) -> int:
    """Pack scratchpad DMA control register value."""
    return (sid << 30) | ((num_rows - 1) << 25) | ((num_cols - 1) << 20) | (full_cols - 1)


def sdma_ctl_expr(name: str, sid: int, num_rows: int, num_cols: int, full_cols: int) -> str:
    """Emit C statement that defines sdma_ctl (generated kernels only)."""
    val = sdma_ctl_val(sid, num_rows, num_cols, full_cols)
    return f"    int {name} = {val};\n"


def elementwise_params(total: int, width: int, binary: bool):
    rows = math.ceil(total / width)
    sp_rows = min(rows, TILE)
    tile_count = math.ceil(rows / sp_rows)
    ctl0 = sdma_ctl_val(0, sp_rows, width, width)
    values = [tile_count, sp_rows, ctl0]
    if binary:
        values.append(sdma_ctl_val(1, sp_rows, width, width))
    values.append(sp_rows * width * 2)
    start = 12 if binary else 8
    return {start + 4*i: value for i,value in enumerate(values)}


def padded_elementwise_rows(total: int, width: int):
    rows = math.ceil(total / width)
    sp_rows = min(rows, TILE)
    return math.ceil(rows / sp_rows) * sp_rows


def gemm_params(M: int, N: int, K: int):
    tm, tn, tk = min(TILE,M), min(TILE,N), min(TILE,K)
    ks = math.ceil(max(K,1)/TILE)*TILE
    return {44: sdma_ctl_val(0,1,TILE,TILE), 48: tn, 52: (1 << tk)-1,
            56: tm, 60: sdma_ctl_val(0,tm,tk,ks),
            64: sdma_ctl_val(1,tn,tk,ks), 68: sdma_ctl_val(1,tm,tn,N)}


def softmax_params(rows: int, width: int):
    return {8: rows, 12: width*2, 16: sdma_ctl_val(0,1,width,width), 20: (1 << width)-1}


def maxpool_params(H: int, W: int, C: int, pool: int, stride: int):
    ho = (H-pool)//stride+1
    return {8:C,12:ho,16:pool,20:stride,24:H*W*2,28:ho*W*2,
            32:sdma_ctl_val(0,H,W,W),36:sdma_ctl_val(0,ho,W,W)}


def layernorm_params(D: int, eps: float):
    # Preserve the decimal precision of the former generated float literals.
    return {20:D,24:float(f'{1.0/D:.10f}'),28:float(f'{eps:.8f}'),
            32:D//TILE,36:sdma_ctl_val(0,1,TILE,TILE)}


# Centered cubic coefficients in ascending order. Segment zero approximates
# Phi(x); other segments approximate x*(1-Phi(x)) to avoid tail cancellation.
GELU_PIECEWISE_COEFFICIENTS = {'none': [[0.6913584491557443, 0.3519983766070158, -0.08381987026836278, -0.04275377076635649],
          [0.10039770845317846,
           -0.12750314969422996,
           0.008656793580569415,
           0.05732811221318485],
          [0.01552971379613666,
           -0.037675445958964035,
           0.037054271187196314,
           -0.01523642179082706],
          [0.0008007818027046613,
           -0.0028096086027507954,
           0.005007697836639048,
           -0.004428591619661601]],
 'tanh': [[0.6913223817848316,
           0.35181731392073684,
           -0.08399725271925876,
           -0.04263949291974767],
          [0.10061172779336752,
           -0.12774614276762306,
           0.007874582528436503,
           0.0572944669770254],
          [0.015092712590372414,
           -0.038017190047498824,
           0.037810901989403144,
           -0.015129139617212949],
          [0.0006016605348402953,
           -0.0024098836761979226,
           0.004855320186598849,
           -0.004602923825448034]]}
