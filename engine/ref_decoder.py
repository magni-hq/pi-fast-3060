"""Plain-torch fp32 re-implementation of the pi0.5 action decoder (10 flow-matching steps), from raw weights.

This is the executable spec for the CUDA decoder megakernel. It captures openpi's own denoise_step inputs
(prefix KV cache, pad mask, noise) and checks every step's velocity against openpi.

Decoder per step (action expert = Gemma-300M: width 1024, 18 layers, 8 q heads / 1 kv head, head_dim 256,
mlp 4096, gelu-tanh), T = action_horizon tokens:
    cond  = silu(W_out silu(W_in sincos(t) + b_in) + b_out)              # depends only on t
    x     = action_in_proj(x_t)                                          # [T, 1024]
    per layer:  xn, g1 = adarms(x, cond);  q,k,v = xn Wq, xn Wk, xn Wv;  rope(q, k) at pos = n_prefix_valid + i
                a = softmax(q [Kp; k]^T / 16) [Vp; v]   (prefix keys masked by pad mask, suffix fully visible)
                x = x + g1 * (a Wo);  xn, g2 = adarms(x, cond);  x = x + g2 * ((gelu(xn Wg) * xn Wu) Wd)
    v_t   = action_out_proj(adarms(x, cond).xn);   x_t += dt * v_t
adarms(x, c): (scale, shift, gate) = dense(c);  xn = x * rsqrt(mean(x^2) + 1e-6) * (1 + scale) + shift

    cd /workspace/openpi && .venv/bin/python /workspace/pi-fast-3060/engine/ref_decoder.py \
        --ckpt /workspace/ckpt/pi05_libero_pytorch --obs /workspace/FlashRT/examples/thor/assets/pi05_libero.npz
"""
from __future__ import annotations

import argparse
import dataclasses
import math

import numpy as np
import torch
import torch.nn.functional as F

D, L, H, HD, FF = 1024, 18, 8, 256, 4096


def sincos(t: torch.Tensor, dim: int = D, min_period: float = 4e-3, max_period: float = 4.0) -> torch.Tensor:
    frac = torch.linspace(0.0, 1.0, dim // 2, dtype=torch.float64, device=t.device)
    period = min_period * (max_period / min_period) ** frac
    x = (2 * math.pi / period)[None, :] * t.double()[:, None]
    return torch.cat([torch.sin(x), torch.cos(x)], dim=1).float()


@dataclasses.dataclass
class DecoderWeights:
    """fp32 copies of everything the decoder reads (cuda)."""

    w: dict[str, torch.Tensor]

    @classmethod
    def from_model(cls, model) -> "DecoderWeights":
        sd = {k: v.detach().float() for k, v in model.state_dict().items()}
        p = "paligemma_with_expert.gemma_expert.model."
        w = {k: sd[k] for k in ("action_in_proj.weight", "action_in_proj.bias", "action_out_proj.weight",
                                "action_out_proj.bias", "time_mlp_in.weight", "time_mlp_in.bias",
                                "time_mlp_out.weight", "time_mlp_out.bias")}
        w["final_norm.w"], w["final_norm.b"] = sd[p + "norm.dense.weight"], sd[p + "norm.dense.bias"]
        for i in range(L):
            q = f"{p}layers.{i}."
            for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                      "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                w[f"{i}.{n.split('.')[1]}"] = sd[q + n + ".weight"]
            for n in ("input_layernorm", "post_attention_layernorm"):
                w[f"{i}.{n}.w"], w[f"{i}.{n}.b"] = sd[q + n + ".dense.weight"], sd[q + n + ".dense.bias"]
        return cls(w)

    @classmethod
    def from_safetensors(cls, path: str, device: str = "cuda") -> "DecoderWeights":
        from safetensors import safe_open

        class _M:  # minimal stand-in exposing state_dict() over the needed tensors
            def __init__(self):
                self.f = safe_open(path, "pt", device=device)

            def state_dict(self):
                return {k: self.f.get_tensor(k) for k in self.f.keys()
                        if "paligemma_with_expert.paligemma" not in k and "lm_head" not in k}

        return cls.from_model(_M())


def adarms(x, c, w, b, eps=1e-6):
    scale, shift, gate = (c @ w.T + b).chunk(3, dim=-1)
    xn = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return xn * (1 + scale) + shift, gate


def rope(x, pos, theta=10000.0):  # x [..., T, HD], pos [T]
    inv = 1.0 / theta ** (torch.arange(0, HD, 2, device=x.device, dtype=torch.float32) / HD)
    ang = pos.float()[:, None] * inv[None, :]
    cos, sin = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)
    x1, x2 = x[..., : HD // 2], x[..., HD // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


def denoise_step(W: DecoderWeights, kp, vp, n_valid, x_t, t):
    """kp/vp: per-layer [P, HD] fp32 prefix keys (rope applied) / values, already compacted to valid rows."""
    w = W.w
    c = F.silu(sincos(t.reshape(1)) @ w["time_mlp_in.weight"].T + w["time_mlp_in.bias"])
    c = F.silu(c @ w["time_mlp_out.weight"].T + w["time_mlp_out.bias"])  # [1, D]
    x = x_t @ w["action_in_proj.weight"].T + w["action_in_proj.bias"]  # [T, D]
    T = x.shape[0]
    pos = n_valid + torch.arange(T, device=x.device)
    for i in range(L):
        xn, g1 = adarms(x, c, w[f"{i}.input_layernorm.w"], w[f"{i}.input_layernorm.b"])
        q = rope((xn @ w[f"{i}.q_proj"].T).view(T, H, HD).transpose(0, 1), pos)  # [H, T, HD]
        k = rope(xn @ w[f"{i}.k_proj"].T, pos)  # [T, HD]
        v = xn @ w[f"{i}.v_proj"].T
        K, V = torch.cat([kp[i], k]), torch.cat([vp[i], v])
        a = torch.softmax(q @ K.T / math.sqrt(HD), -1) @ V  # [H, T, HD]
        x = x + g1 * (a.transpose(0, 1).reshape(T, H * HD) @ w[f"{i}.o_proj"].T)
        xn, g2 = adarms(x, c, w[f"{i}.post_attention_layernorm.w"], w[f"{i}.post_attention_layernorm.b"])
        m = F.gelu(xn @ w[f"{i}.gate_proj"].T, approximate="tanh") * (xn @ w[f"{i}.up_proj"].T)
        x = x + g2 * (m @ w[f"{i}.down_proj"].T)
    xn, _ = adarms(x, c, w["final_norm.w"], w["final_norm.b"])
    return xn @ w["action_out_proj.weight"].T + w["action_out_proj.bias"]


def capture_prefix(model, kv, pad):
    """openpi DynamicCache + pad mask -> per-layer compacted fp32 K, V lists and n_valid."""
    keep = pad[0].bool()
    ks, vs = [], []
    for i in range(L):
        k, v = (kv.layers[i].keys, kv.layers[i].values) if hasattr(kv, "layers") else kv[i]
        ks.append(k[0, 0, : keep.numel()][keep].float())
        vs.append(v[0, 0, : keep.numel()][keep].float())
    return ks, vs, int(keep.sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pi05_libero")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--obs", required=True)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--dump", default=None, help="save prefix KV + per-step tensors for kernel tests (.pt)")
    a = ap.parse_args()

    from openpi.policies import policy_config
    from openpi.training import config as _config

    cfg = _config.get_config(a.config)
    cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, pytorch_compile_mode=None))
    policy = policy_config.create_trained_policy(cfg, a.ckpt, pytorch_device="cuda:0")
    model = policy._model  # noqa: SLF001
    steps = []
    orig = model.denoise_step

    def hook(state, pad, kv, x_t, t):
        if not steps:
            steps.append(("prefix", capture_prefix(model, kv, pad)))
        v = orig(state, pad, kv, x_t, t)
        steps.append((x_t.detach().float().clone(), t.detach().float().clone(), v.detach().float().clone()))
        return v

    model.denoise_step = hook
    d = np.load(a.obs)
    i = a.frame
    obs = {"observation/image": d[f"img_{i}"], "observation/wrist_image": d[f"wrist_{i}"],
           "observation/state": d[f"state_{i}"], "prompt": "pick up the black bowl and place it on the plate"}
    noise = np.random.default_rng(2026 + i).standard_normal((cfg.model.action_horizon, cfg.model.action_dim))
    with torch.no_grad():
        policy.infer(obs, noise=noise.astype(np.float32))
        (_, (kp, vp, n_valid)), rest = steps[0], steps[1:]
        W = DecoderWeights.from_model(model)
        print(f"prefix valid tokens {n_valid}, steps {len(rest)}")
        x = rest[0][0][0]
        for s, (xt, t, v) in enumerate(rest):
            mine_same_in = denoise_step(W, kp, vp, n_valid, xt[0], t)  # openpi's x_t as input
            mine_chain = denoise_step(W, kp, vp, n_valid, x, t)  # our own trajectory
            cos = F.cosine_similarity(mine_same_in.flatten(), v[0].flatten(), dim=0).item()
            err = (mine_same_in - v[0]).abs().max().item()
            print(f"step {s} t={t.item():.2f}  v cos {cos:.6f} max|err| {err:.4f}   chained x drift "
                  f"{(x - xt[0]).abs().max().item():.4f}")
            x = x + (-1.0 / len(rest)) * mine_chain
        final_openpi = rest[-1][0][0] + (-1.0 / len(rest)) * rest[-1][2][0]
        print("final x cos vs openpi", F.cosine_similarity(x.flatten(), final_openpi.flatten(), dim=0).item())
        if a.dump:
            torch.save({"kp": [k.cpu() for k in kp], "vp": [v.cpu() for v in vp], "n_valid": n_valid,
                        "noise": rest[0][0][0].cpu(), "x_final_openpi": final_openpi.cpu(), "x_final_ref": x.cpu(),
                        "v_openpi": [r[2][0].cpu() for r in rest], "t": [r[1].cpu() for r in rest]}, a.dump)
            print("dumped", a.dump)


if __name__ == "__main__":
    main()
