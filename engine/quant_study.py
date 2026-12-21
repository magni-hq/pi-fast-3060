"""Prefix precision study (fake quantization in the fp32 spec): which prefix GEMMs can take int4 activations?

For every configuration, the prefix K/V is computed by the fp32 spec (engine/ref_prefix.py) with chosen GEMMs
fake-quantized, then the fp32 decoder spec runs the 10 steps with openpi JAX's fixed noise; we report the action
cosine vs openpi JAX per frame. Configurations:
  w8a8       : every GEMM int8 weights per channel, int8 activations per (row, 128) group (= the current engine)
  mlp4_gG    : MLP GEMMs (SigLIP fc1/fc2, Gemma gate/up/down) int4 weights + int4 activations, group G along K for
               both, symmetric; everything else w8a8
  mlp4h_gG   : same with a block-diagonal Hadamard (block = G) applied to both operands along K (exact in fp32,
               so it only changes what is quantized)
  all4h_gG   : every GEMM int4 with Hadamard

    cd /workspace/pi-fast-3060 && /workspace/openpi/.venv/bin/python -m engine.quant_study --frames 0 1 2
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import torch
import torch.nn.functional as F

from engine import ref_prefix as rp
from engine.test_decoder import CKPT, OBS, PROMPT, REF, cos, spec, tokenize, unnorm
from engine.ref_decoder import DecoderWeights


def hadamard(n: int, device) -> torch.Tensor:
    h = torch.ones(1, 1, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def fq(x: torch.Tensor, bits: int, group: int | None) -> torch.Tensor:
    """Symmetric fake quantization along the last dim; group None = whole row."""
    qmax = 2 ** (bits - 1) - 1
    shp = x.shape
    g = x.reshape(*shp[:-1], -1, group if group else shp[-1])
    s = g.abs().amax(-1, keepdim=True).clamp_min(1e-12) / qmax
    return (torch.round(g / s).clamp(-qmax - 1, qmax) * s).reshape(shp)


class QLinear:
    """y = x W^T under a configuration: (abits, wbits, group, hadamard)."""

    def __init__(self, mode, w_group="same"):
        self.mode = mode
        self.w_group = w_group  # "same" = activation group; None = per output channel

    def __call__(self, x: torch.Tensor, w: torch.Tensor, kind: str) -> torch.Tensor:
        m = self.mode(kind)
        if m is None or m[0] is None or len(m) == 4:  # (a_bits, w_bits, group, hadamard on group blocks)
            a_bits, w_bits, group, had = m if m is not None else (None, None, None, False)
            hb, ag = group, group
        else:  # (a_bits, w_bits, act group or None = per row, hadamard block): per-channel int4 weights
            a_bits, w_bits, ag, hb, _ = m
            had = hb > 0
            group = hb
        if a_bits is None:
            return x @ w.T
        pad = (-x.shape[-1]) % 128
        if pad:  # the engine zero-pads K to a multiple of 128 (SigLIP fc2: 4304 -> 4352)
            x = F.pad(x, (0, pad))
            w = F.pad(w, (0, pad))
        if had:
            Hm = hadamard(hb, x.device)
            x = (x.reshape(*x.shape[:-1], -1, hb) @ Hm).reshape(x.shape)
            w = (w.reshape(w.shape[0], -1, hb) @ Hm).reshape(w.shape)
        if len(m) == 5:
            return fq(x, a_bits, ag) @ fq(w, w_bits, None).T
        xa = fq(x, a_bits, ag if a_bits == 4 else 128)
        wg = getattr(self, "w_group", "same")
        wq = fq(w, w_bits, (group if wg == "same" else wg) if w_bits == 4 else None)
        return xa @ wq.T


def siglip(W, img, ql):
    x = rp.patchify(img) @ W["patch.w"].T + W["patch.b"] + W["pos"]
    for i in range(rp.VL):
        h = F.layer_norm(x, (rp.VD,), W[f"v{i}.layer_norm1.w"], W[f"v{i}.layer_norm1.b"], rp.LN_EPS)
        wqkv = torch.cat([W[f"v{i}.{n}.w"] for n in ("q_proj", "k_proj", "v_proj")])
        bqkv = torch.cat([W[f"v{i}.{n}.b"] for n in ("q_proj", "k_proj", "v_proj")])
        q, k, v = (ql(h, wqkv, "sqkv") + bqkv).split(rp.VD, -1)
        q, k, v = (t.view(rp.NP, rp.VH, rp.VHD).transpose(0, 1) for t in (q, k, v))
        a = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(rp.VHD), -1) @ v
        x = x + ql(a.transpose(0, 1).reshape(rp.NP, rp.VD), W[f"v{i}.out_proj.w"], "so") + W[f"v{i}.out_proj.b"]
        h = F.layer_norm(x, (rp.VD,), W[f"v{i}.layer_norm2.w"], W[f"v{i}.layer_norm2.b"], rp.LN_EPS)
        h = F.gelu(ql(h, W[f"v{i}.fc1.w"], "fc1") + W[f"v{i}.fc1.b"], approximate="tanh")
        x = x + ql(h, W[f"v{i}.fc2.w"], "fc2") + W[f"v{i}.fc2.b"]
    return F.layer_norm(x, (rp.VD,), W["post_ln.w"], W["post_ln.b"], rp.LN_EPS)


def gemma(W, x, ql):
    n = x.shape[0]
    pos = torch.arange(n, device=x.device)
    inv = rp.rope_inv_freq("exact")
    ks, vs = [], []
    for i in range(rp.L):
        xn = rp.rms(x, W[f"{i}.input_layernorm"])
        wqkv = torch.cat([W[f"{i}.q_proj"], W[f"{i}.k_proj"], W[f"{i}.v_proj"]])
        q, k, v = ql(xn, wqkv, "gqkv").split([2048, 256, 256], -1)
        k = rp.rope(k, pos, inv)
        ks.append(k)
        vs.append(v)
        if i == rp.L - 1:
            break
        q = rp.rope(q.view(n, rp.H, rp.HD).transpose(0, 1), pos, inv)
        a = torch.softmax(q @ k.T / math.sqrt(rp.HD), -1) @ v
        x = x + ql(a.transpose(0, 1).reshape(n, rp.H * rp.HD), W[f"{i}.o_proj"], "go")
        xn = rp.rms(x, W[f"{i}.post_attention_layernorm"])
        gu = ql(xn, torch.cat([W[f"{i}.gate_proj"], W[f"{i}.up_proj"]]), "gu")
        g, u = gu.chunk(2, -1)
        x = x + ql(F.gelu(g, approximate="tanh") * u, W[f"{i}.down_proj"], "dn")
    return ks, vs


MLP = ("fc1", "fc2", "gu", "dn")


def configs():
    w8 = (8, 8, 128, False)
    cur = (4, 4, 64, 64, 0)  # the engine: int4 act groups of 64, Hadamard-64, per-channel int4 weights
    out0 = {"engine": lambda kind: cur if kind in MLP else w8}
    # v6 study: the engine of v5 (gate/up per-row + H_2048) plus int4 attention projections
    v5 = {"gu": (4, 4, None, 2048, 0)}
    g64 = (4, 4, 64, 64, 0)
    row2048, row128 = (4, 4, None, 2048, 0), (4, 4, None, 128, 0)
    variants = {
        "v5": {},
        "v5_gqkv_row": {"gqkv": row2048},
        "v5_gqkv_g64": {"gqkv": g64},
        "v5_go_g64": {"go": g64},
        "v5_go_row": {"go": row2048},
        "v5_sqkv_g64": {"sqkv": g64},
        "v5_so_g64": {"so": g64},
        "v5_gattn_g64": {"gqkv": g64, "go": g64},
        "v5_sattn_g64": {"sqkv": g64, "so": g64},
        "v5_allattn_g64": {"gqkv": g64, "go": g64, "sqkv": g64, "so": g64},
    }
    for name, extra in variants.items():
        m = {**v5, **extra}
        out0[name] = lambda kind, m=m: m.get(kind, cur if kind in MLP else w8)
    for hb in (64, 256, 2048):
        out0[f"gu_row_h{hb}"] = lambda kind, hb=hb: (4, 4, None, hb, 0) if kind == "gu" else cur if kind in MLP else w8
    out0["gu_fc1_row_h64"] = lambda kind: (4, 4, None, 64, 0) if kind in ("gu", "fc1") else cur if kind in MLP else w8
    out0["gu_row_h2048_fc1_row_h128"] = lambda kind: ((4, 4, None, 2048, 0) if kind == "gu" else (4, 4, None, 128, 0)
                                                      if kind == "fc1" else cur if kind in MLP else w8)
    out = {"fp32": lambda kind: (None, None, None, False), "w8a8": lambda kind: w8}
    for g in (64, 128):
        out[f"mlp4_g{g}"] = lambda kind, g=g: (4, 4, g, False) if kind in MLP else w8
        out[f"mlp4h_g{g}"] = lambda kind, g=g: (4, 4, g, True) if kind in MLP else w8
        out[f"all4h_g{g}"] = lambda kind, g=g: (4, 4, g, True)
    out["mlpw4a8"] = lambda kind: (8, 4, 64, False) if kind in MLP else w8
    out["mlp4h_g64_wc"] = lambda kind: (4, 4, 64, True) if kind in MLP else w8
    out.update(out0)
    out["mlp4h_g32_wc"] = lambda kind: (4, 4, 32, True) if kind in MLP else w8
    out["all4h_g64_wc"] = lambda kind: (4, 4, 64, True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--configs", nargs="*", default=None)
    a = ap.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    ref = np.load(REF)
    d = np.load(OBS)
    toks = tokenize(PROMPT)
    W = rp.PrefixWeights.from_safetensors(CKPT + "/model.safetensors")
    lang = rp.embed_tokens(W, toks.cuda())
    W.w.pop("embed")
    torch.cuda.empty_cache()
    cfgs = configs()
    names = a.configs or list(cfgs)
    kvs = {}
    with torch.no_grad():
        for name in names:
            ql = QLinear(cfgs[name], None if name.endswith("_wc") else "same")
            for i in a.frames:
                imgs = [rp.preprocess_image(torch.from_numpy(d[f"{v}_{i}"]).cuda()) for v in ("img", "wrist")]
                x = torch.cat([rp.project(W, siglip(W, im, ql)) for im in imgs] + [lang])
                ks, vs = gemma(W, x, ql)
                kvs[(name, i)] = ([k.cpu() for k in ks], [v.cpu() for v in vs], x.shape[0])
            print("prefix done", name, flush=True)
    del W
    torch.cuda.empty_cache()
    w = DecoderWeights.from_safetensors(CKPT + "/model.safetensors").w
    with torch.no_grad():
        for name in names:
            cs = []
            for i in a.frames:
                ks, vs, n = kvs[(name, i)]
                noise = torch.from_numpy(ref[f"noise_{i}"]).cuda().float()
                xf = spec(w, [k.cuda() for k in ks], [v.cuda() for v in vs], n, noise)
                cs.append(cos(unnorm(xf), ref[f"actions_{i}"]))
            print(f"{name:12s} actions cos vs JAX: " + " ".join(f"{c:.6f}" for c in cs) + f"   mean {np.mean(cs):.6f}",
                  flush=True)


if __name__ == "__main__":
    main()
