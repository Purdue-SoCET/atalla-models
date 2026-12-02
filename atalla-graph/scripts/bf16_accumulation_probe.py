#!/usr/bin/env python3
"""How much GEMM error is inherent in BF16 accumulation over K tiles?

The tiled GEMM kernel keeps the partial sum of each output tile in a BF16
scratchpad and adds one 32-wide K tile at a time, so the partial sum is rounded
to BF16 ``ceil(K / 32)`` times (functional_sim ``SystolicArray.compute_tile`` rounds
each 32-term dot product once; ``gemm.vv`` plus the accumulate add rounds again).
The validation reference (PyTorch BF16 on CPU) equals the exact product rounded
to BF16 once.  This script separates the two for every GEMM layer of AlexNetSmall
at a given scale, with host arithmetic only (no simulator, no compiler):

  exact      float64 product of the BF16 operands (reference inputs to the layer)
  torch_bf16 the layer evaluated by PyTorch in BF16 (what run_graph compares with)
  model      NumPy model of the kernel: bias-initialised C, per-K-tile BF16 rounding
  fp32_acc   the same loop with the partial sum kept in float32, rounded once at the end

Usage (from atalla-graph/):
    python scripts/bf16_accumulation_probe.py --scale 1.0 --seed 42 [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from model.alexnet_small import AlexNetSmall  # noqa: E402

TILE = 32


def bf16_round(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> BF16, returned as float32 (same as functional_sim)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    return ((u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)).view(np.float32)


def _err(a: np.ndarray, ref: np.ndarray) -> dict:
    a = a.astype(np.float64).ravel()
    r = ref.astype(np.float64).ravel()
    return {
        "cos": float(a @ r / (np.linalg.norm(a) * np.linalg.norm(r))),
        "rel_l2": float(np.linalg.norm(a - r) / np.linalg.norm(r)),
        "rel_max": float(np.abs(a - r).max() / np.abs(r).max()),
    }


def kernel_model(A: np.ndarray, W: np.ndarray, bias: np.ndarray | None, *, fp32_acc: bool) -> np.ndarray:
    """``C = A @ W (+ bias)`` accumulated one 32-wide K tile at a time."""
    M, K = A.shape
    C = np.zeros((M, W.shape[1]), dtype=np.float32)
    if bias is not None:
        C += bias[None, :].astype(np.float32)
    for k0 in range(0, K, TILE):
        part = A[:, k0:k0 + TILE] @ W[k0:k0 + TILE]
        C = C + part if fp32_acc else bf16_round(C + bf16_round(part))
    return bf16_round(C)


def probe(scale: float, seed: int) -> list[dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = AlexNetSmall(scale=scale, num_classes=10)
    x = torch.randn(1, 3, 32, 32)
    mb = model.bfloat16().eval()
    h = x.bfloat16()
    rows = []

    def record(name, A, W, bias, torch_out, bias_in_gemm):
        # exact: float64 on the BF16 operands; conv folds the bias into C, linear
        # adds it in a separate add node (compare the matmul alone).
        exact = A.astype(np.float64) @ W.astype(np.float64)
        b = bias if bias_in_gemm else None
        if b is not None:
            exact = exact + b.astype(np.float64)[None, :]
        row = {"layer": name, "M": int(A.shape[0]), "N": int(W.shape[1]), "K": int(A.shape[1]),
               "K_tiles": int(np.ceil(A.shape[1] / TILE)),
               "model_vs_exact": _err(kernel_model(A, W, b, fp32_acc=False), exact),
               "fp32_acc_vs_exact": _err(kernel_model(A, W, b, fp32_acc=True), exact),
               "bf16_of_exact_vs_exact": _err(bf16_round(exact.astype(np.float32)), exact)}
        if torch_out is not None:
            row["torch_bf16_vs_exact"] = _err(torch_out, exact)
            row["model_vs_torch_bf16"] = _err(kernel_model(A, W, b, fp32_acc=False), torch_out)
        rows.append(row)

    with torch.no_grad():
        for i, (conv, pool) in enumerate([(mb.conv1, True), (mb.conv2, True), (mb.conv3, False),
                                          (mb.conv4, False), (mb.conv5, True)]):
            A = F.unfold(h.float(), 3, padding=1)[0].T.numpy()                   # (M, K), (c, r, s) order
            W = conv.weight.float().reshape(conv.out_channels, -1).T.numpy()     # (K, N)
            out = conv(h)
            tout = out.float().numpy()[0].reshape(conv.out_channels, -1).T       # (M, N)
            record("conv2d" + (f"_{i}" if i else ""), A, W, conv.bias.float().numpy(), tout, True)
            h = F.relu(out)
            if pool:
                h = mb.pool(h)
        h = torch.flatten(h, 1)
        for i, fc in enumerate([mb.fc1, mb.fc2, mb.fc3]):
            A = h.float().numpy()
            W = fc.weight.float().T.numpy()
            tout = (h @ fc.weight.transpose(-1, -2)).float().numpy()             # lowered Linear: matmul then add
            record("matmul" + (f"_{i}" if i else ""), A, W, None, tout, False)
            h = fc(h)
            if i < 2:
                h = F.relu(h)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    rows = probe(args.scale, args.seed)
    print(f"AlexNetSmall scale {args.scale}, seed {args.seed}: rel_l2 against the exact product of the BF16 operands")
    print(f"{'layer':10s} {'M':>5s} {'N':>5s} {'K':>5s} {'Kt':>4s} {'kernel model':>13s} {'fp32 partial':>13s} "
          f"{'torch bf16':>11s} {'model vs torch':>15s}")
    for r in rows:
        print(f"{r['layer']:10s} {r['M']:5d} {r['N']:5d} {r['K']:5d} {r['K_tiles']:4d} "
              f"{r['model_vs_exact']['rel_l2']:13.6f} {r['fp32_acc_vs_exact']['rel_l2']:13.6f} "
              f"{r['torch_bf16_vs_exact']['rel_l2']:11.6f} {r['model_vs_torch_bf16']['rel_l2']:15.6f}")
    if args.json:
        Path(args.json).write_text(json.dumps({"scale": args.scale, "seed": args.seed, "layers": rows}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
