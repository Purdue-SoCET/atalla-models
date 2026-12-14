#!/usr/bin/env python3
"""Run full-size GPT-2 small through the packed kernels and compare the logits.

Every kernel of the forward pass runs on the Rust functional simulator at its
real shape, each fed the previous kernel's simulated output, and the last
token's 50257 logits are compared with a float reference computed here in
NumPy from the same weights.

    python bench/gpt2_validate.py --weights model.safetensors --tokens 50256
    python bench/gpt2_validate.py --weights model.safetensors --tokens 464,3290,318
    python bench/gpt2_validate.py --random                      # pipeline self-test

``--weights`` is the ``model.safetensors`` of openai-community/gpt2 (read here
directly; no extra packages). ``--random`` uses GPT-2-shaped random weights,
which exercises every kernel but says nothing about real accuracy.

The tokens (at most 32) go through all 12 layers together with a causal mask,
so with one token attention is over that token alone. Token and position
embeddings are looked up on the host and added by the add kernel. Linear
layers are plain BF16 matmuls with the bias preloaded into the output.

Reported: the selected token against the reference, logit errors, how many
logits fall outside ``|err| <= atol + rtol * |ref|``, and the error of the
residual stream after each layer, both against the chained reference (drift)
and against a reference restarted from that layer's simulated input (what the
layer itself adds).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gemm_packed_check as gp  # noqa: E402
from gemm_packed_check import RUST, ce, halfwords  # noqa: E402

D, HEADS, DH, HID, VOCAB, LAYERS, EPS = 768, 12, 64, 3072, 50257, 12, 1e-5
MASK_NEG = -1.0e4


# --- weights ---------------------------------------------------------------------
def load_safetensors(path: Path) -> dict[str, np.ndarray]:
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    n = struct.unpack("<Q", bytes(raw[:8]))[0]
    header = json.loads(bytes(raw[8:8 + n]))
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if meta["dtype"] != "F32":
            continue
        a, b = meta["data_offsets"]
        out[name.removeprefix("transformer.")] = np.frombuffer(raw[8 + n + a:8 + n + b], dtype="<f4").reshape(meta["shape"])
    return out


def random_weights(seed: int) -> dict[str, np.ndarray]:
    r = np.random.default_rng(seed)
    f = lambda *s, sc=0.05: (r.standard_normal(s) * sc).astype(np.float32)
    w = {"wte.weight": f(VOCAB, D, sc=0.14), "wpe.weight": f(1024, D, sc=0.05),
         "ln_f.weight": 1 + f(D, sc=0.1), "ln_f.bias": f(D)}
    for i in range(LAYERS):
        p = f"h.{i}."
        w.update({p + "ln_1.weight": 1 + f(D, sc=0.1), p + "ln_1.bias": f(D),
                  p + "attn.c_attn.weight": f(D, 3 * D, sc=0.1), p + "attn.c_attn.bias": f(3 * D),
                  p + "attn.c_proj.weight": f(D, D, sc=0.1), p + "attn.c_proj.bias": f(D),
                  p + "ln_2.weight": 1 + f(D, sc=0.1), p + "ln_2.bias": f(D),
                  p + "mlp.c_fc.weight": f(D, HID, sc=0.08), p + "mlp.c_fc.bias": f(HID),
                  p + "mlp.c_proj.weight": f(HID, D, sc=0.06), p + "mlp.c_proj.bias": f(D)})
    return w


# --- float reference --------------------------------------------------------------
def ref_ln(x, g, b):
    x = x.astype(np.float64)
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + EPS) * g + b


def ref_gelu(x):
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


def ref_block(x, w, i):
    """One transformer block in float64. Returns the new residual stream."""
    p = f"h.{i}."
    T = x.shape[0]
    h = ref_ln(x, w[p + "ln_1.weight"], w[p + "ln_1.bias"])
    qkv = h @ w[p + "attn.c_attn.weight"].astype(np.float64) + w[p + "attn.c_attn.bias"]
    mask = np.triu(np.full((T, T), MASK_NEG), 1)
    heads = []
    for hd in range(HEADS):
        q, k, v = (qkv[:, j * D + hd * DH:j * D + (hd + 1) * DH] for j in range(3))
        s = q @ k.T / math.sqrt(DH) + mask
        e = np.exp(s - s.max(-1, keepdims=True))
        heads.append((e / e.sum(-1, keepdims=True)) @ v)
    a = np.concatenate(heads, -1) @ w[p + "attn.c_proj.weight"].astype(np.float64) + w[p + "attn.c_proj.bias"]
    x = x + a
    h = ref_ln(x, w[p + "ln_2.weight"], w[p + "ln_2.bias"])
    h = ref_gelu(h @ w[p + "mlp.c_fc.weight"].astype(np.float64) + w[p + "mlp.c_fc.bias"])
    return x + h @ w[p + "mlp.c_proj.weight"].astype(np.float64) + w[p + "mlp.c_proj.bias"]


# --- kernels on the simulator ------------------------------------------------------
class Device:
    def __init__(self) -> None:
        self.packets = 0
        self.by_kind: dict[str, int] = {}

    def _run(self, kind: str, img, asm: str, out: int, n: int) -> np.ndarray:
        data = img.render_data_mem(include_zeros=True)
        prog = ce._bc.compile_prepacked_asm(asm)[0].split("\n.data")[0].strip()
        with tempfile.TemporaryDirectory() as td:
            mem, packets = gp.run(ce.render_testfile(prog, data), Path(td), "k")
        self.packets += packets
        self.by_kind[kind] = self.by_kind.get(kind, 0) + packets
        bits = np.array(halfwords(mem, out, n), dtype=np.uint32) << 16
        return bits.view(np.float32).astype(np.float32)

    @staticmethod
    def _put(img, addr: int, values: np.ndarray) -> None:
        for i, v in enumerate(np.asarray(values, dtype=np.float32).ravel()):
            img.bf16(addr + 2 * i, float(v))

    def linear(self, a: np.ndarray, w_kn: np.ndarray, bias: np.ndarray | None) -> np.ndarray:
        M, K = a.shape
        N = w_kn.shape[1]
        ks = ce._gemm_k_stride(K)
        a_addr = 0x1000
        w_addr = a_addr + ce._align_data(M * ks * 2)
        c_addr = w_addr + ce._align_data(N * ks * 2)
        z_addr = c_addr + M * N * 2
        img = ce.DRAMWriter()
        ce._write_gemm_params(img, a_addr, w_addr, c_addr, M, N, K, z_addr)
        ce._write_matrix(img, a_addr, ce._padded_gemm_a(a, K), M, ks)
        ce._write_gemm_rhs_weight(img, w_addr, w_kn)
        if bias is not None:
            ce._write_matrix(img, c_addr, np.tile(np.asarray(bias).reshape(1, N), (M, 1)), M, N)
        else:
            ce._write_zeros(img, c_addr, M * N)
        ce._write_zeros(img, z_addr, ce.TILE)
        asm = ce._ek.gemm_packed_asm(M, N, K, a_addr, w_addr, c_addr, c_zero=bias is None)[0]
        return self._run("matmul", img, asm, c_addr, M * N).reshape(M, N)

    def eltwise(self, op: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        total = a.size
        width = min(total, 32)
        rows = math.ceil(total / width)
        a_addr = 0x1000
        b_addr = a_addr + ce._align_data(rows * width * 2)
        c_addr = b_addr + ce._align_data(rows * width * 2)
        img = ce.DRAMWriter()
        for i, v in enumerate((a_addr, b_addr, c_addr)):
            img.u32(ce.ADDR_TABLE + 4 * i, v)
        pad = np.zeros(rows * width, dtype=np.float32)
        for addr, x in ((a_addr, a), (b_addr, b)):
            pad[:] = 0
            pad[:total] = np.asarray(x, dtype=np.float32).ravel()
            self._put(img, addr, pad)
        asm = ce._ek.eltwise_packed_asm(op, total, width, a_addr, b_addr, c_addr)[0]
        return self._run(op, img, asm, c_addr, total).reshape(a.shape)

    def layernorm(self, x: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
        M, Dm = x.shape
        in0 = 0x1000
        out0 = in0 + ce._align_data(M * Dm * 2)
        gm = out0 + ce._align_data(M * Dm * 2)
        bm = gm + ce._align_data(Dm * 2)
        scr = bm + ce._align_data(Dm * 2)
        img = ce.DRAMWriter()
        for i, v in enumerate((in0, out0, gm, bm, M)):
            img.u32(ce.ADDR_TABLE + 4 * i, v)
        self._put(img, in0, x)
        self._put(img, gm, g)
        self._put(img, bm, b)
        ce._write_zeros(img, scr, 64)
        asm = ce._ek.layernorm_packed_asm(M, Dm, EPS, in0, out0, gm, bm, scr)[0]
        return self._run("layernorm", img, asm, out0, M * Dm).reshape(M, Dm)

    def softmax(self, x: np.ndarray) -> np.ndarray:
        rows, n = x.shape
        in0 = 0x1000
        scr = in0 + ce._align_data(rows * n * 2)
        img = ce.DRAMWriter()
        img.u32(ce.ADDR_TABLE, in0)
        img.u32(ce.ADDR_TABLE + 4, 0)
        self._put(img, in0, x)
        ce._write_zeros(img, scr, 64)
        asm = ce._ek.softmax_packed_asm(rows, n, in0, scr)[0]
        return self._run("softmax", img, asm, in0, rows * n).reshape(rows, n)

    def gelu(self, x: np.ndarray) -> np.ndarray:
        total, width = x.size, 32
        rows = math.ceil(total / width)
        sp_rows = min(rows, 32)
        tiles = math.ceil(rows / sp_rows)
        tile_bytes = sp_rows * width * 2
        in0 = 0x1000
        out0 = in0 + ce._align_data(tiles * tile_bytes)
        img = ce.DRAMWriter()
        for i, v in enumerate((in0, out0, tiles, sp_rows, ce.sdma_ctl_val(0, sp_rows, width, width), tile_bytes)):
            img.u32(ce.ADDR_TABLE + 4 * i, v)
        coeffs = ce._GELU_TANH_WORDS
        for i, c in enumerate(coeffs):
            img.u32(ce.ADDR_TABLE + 24 + 4 * i, ce._f32_bits(c))
        pad = np.zeros(tiles * sp_rows * width, dtype=np.float32)
        pad[:total] = x.ravel()
        self._put(img, in0, pad)
        asm = ce._ek.rowmap_packed_asm("gelu_tanh", pad.size, width, in0, out0, coeffs)[0]
        return self._run("gelu", img, asm, out0, total).reshape(x.shape)

    def block(self, x: np.ndarray, w: dict, i: int) -> np.ndarray:
        p = f"h.{i}."
        T = x.shape[0]
        h = self.layernorm(x, w[p + "ln_1.weight"], w[p + "ln_1.bias"])
        qkv = self.linear(h, w[p + "attn.c_attn.weight"], w[p + "attn.c_attn.bias"])
        scale = np.full((T, T), 1.0 / math.sqrt(DH), dtype=np.float32)
        mask = np.triu(np.full((T, T), MASK_NEG, dtype=np.float32), 1)
        heads = []
        for hd in range(HEADS):
            q, k, v = (qkv[:, j * D + hd * DH:j * D + (hd + 1) * DH] for j in range(3))
            s = self.eltwise("mul", self.linear(q, np.ascontiguousarray(k.T), None), scale)
            if T > 1:
                s = self.eltwise("add", s, mask)
            heads.append(self.linear(self.softmax(s), v, None))
        a = self.linear(np.concatenate(heads, -1), w[p + "attn.c_proj.weight"], w[p + "attn.c_proj.bias"])
        x = self.eltwise("add", x, a)
        h = self.layernorm(x, w[p + "ln_2.weight"], w[p + "ln_2.bias"])
        h = self.gelu(self.linear(h, w[p + "mlp.c_fc.weight"], w[p + "mlp.c_fc.bias"]))
        m = self.linear(h, w[p + "mlp.c_proj.weight"], w[p + "mlp.c_proj.bias"])
        return self.eltwise("add", x, m)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--weights", type=Path, help="model.safetensors of openai-community/gpt2")
    src.add_argument("--random", action="store_true", help="GPT-2-shaped random weights")
    ap.add_argument("--tokens", default="50256", help="comma-separated token ids, at most 32")
    ap.add_argument("--layers", type=int, default=LAYERS, help="run only the first N layers (then ln_f and the head)")
    ap.add_argument("--atol", type=float, default=0.01)
    ap.add_argument("--rtol", type=float, default=0.03)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    if not RUST.exists():
        print("build the Rust simulator first: (cd funcsim-rs && cargo build --release)", file=sys.stderr)
        return 2
    ids = [int(t) for t in args.tokens.split(",")]
    if not 1 <= len(ids) <= 32:
        print("1 to 32 tokens", file=sys.stderr)
        return 2
    w = random_weights(0) if args.random else load_safetensors(args.weights)
    T = len(ids)
    tok = w["wte.weight"][ids].astype(np.float32)
    pos = w["wpe.weight"][:T].astype(np.float32)

    dev = Device()
    t0 = time.time()
    x_ref = tok.astype(np.float64) + pos
    x_dev = dev.eltwise("add", tok, pos)
    layers = []
    print(f"{'layer':>6} {'drift max':>10} {'drift mean':>11} {'own max':>9} {'own mean':>9}   packets so far")
    for i in range(args.layers):
        own = ref_block(x_dev.astype(np.float64), w, i)   # reference restarted from the device's input
        x_ref = ref_block(x_ref, w, i)
        x_dev = dev.block(x_dev, w, i)
        d, o = np.abs(x_dev - x_ref), np.abs(x_dev - own)
        layers.append({"layer": i, "drift_max": float(d.max()), "drift_mean": float(d.mean()),
                       "own_max": float(o.max()), "own_mean": float(o.mean())})
        print(f"{i:>6} {d.max():>10.4f} {d.mean():>11.5f} {o.max():>9.4f} {o.mean():>9.5f}   {dev.packets:,}"
              f"   ({time.time() - t0:.0f} s)", flush=True)
    last_ref = ref_ln(x_ref[-1:], w["ln_f.weight"], w["ln_f.bias"])
    last_dev = dev.layernorm(x_dev[-1:], w["ln_f.weight"], w["ln_f.bias"])
    head = np.ascontiguousarray(w["wte.weight"].T)
    logits_ref = (last_ref @ head.astype(np.float64)).ravel()
    logits_own = (last_dev.astype(np.float64) @ head.astype(np.float64)).ravel()
    logits = dev.linear(last_dev, head, None).ravel().astype(np.float64)

    err = np.abs(logits - logits_ref)
    outside = int((err > args.atol + args.rtol * np.abs(logits_ref)).sum())
    top_ref = np.argsort(-logits_ref)[:5]
    top_dev = np.argsort(-logits)[:5]
    res = {
        "tokens": ids, "layers": args.layers, "packets": dev.packets, "packets_by_kind": dev.by_kind,
        "selected": int(top_dev[0]), "reference": int(top_ref[0]),
        "top5_device": top_dev.tolist(), "top5_reference": top_ref.tolist(),
        "rank_of_reference_choice": int(np.where(np.argsort(-logits) == top_ref[0])[0][0]) + 1,
        "logit_err_max": float(err.max()), "logit_err_mean": float(err.mean()),
        "logits_outside_tolerance": outside,
        "head_only_err_max": float(np.abs(logits - logits_own).max()),
        "head_only_err_mean": float(np.abs(logits - logits_own).mean()),
        "reference_margin_top1_top2": float(logits_ref[top_ref[0]] - logits_ref[top_ref[1]]),
        "per_layer": layers, "seconds": time.time() - t0,
    }
    print(f"\ntokens {ids}: selected {res['selected']}, reference {res['reference']}"
          f" ({'match' if res['selected'] == res['reference'] else 'MISMATCH'})")
    print(f"top 5 here      {res['top5_device']}\ntop 5 reference {res['top5_reference']}")
    print(f"reference margin between its top two logits: {res['reference_margin_top1_top2']:.3f}")
    print(f"logit error: max {res['logit_err_max']:.4f}, mean {res['logit_err_mean']:.5f}; "
          f"{outside} of {VOCAB} outside atol {args.atol} rtol {args.rtol}")
    print(f"LM head alone (same input): max {res['head_only_err_max']:.4f}, mean {res['head_only_err_mean']:.5f}")
    print(f"packets {dev.packets:,}: " + ", ".join(f"{k} {v:,}" for k, v in sorted(dev.by_kind.items(), key=lambda kv: -kv[1])))
    if args.json:
        args.json.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
