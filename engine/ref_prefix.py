"""Plain-torch fp32 re-implementation of the pi0.5 PREFIX (SigLIP + projector + Gemma-2B prefix pass), from raw weights.

This is the executable spec for the CUDA prefix kernels. Its output is exactly what the action decoder consumes
(see ref_decoder.denoise_step): per layer the prefix keys K (RoPE applied) and values V, [n_valid, 256] each,
compacted to the valid (unmasked) prefix rows, plus n_valid. `capture` runs openpi itself (hooks only, no openpi
edits) and saves its intermediates; `check` runs this spec on the same raw input and reports per-stage errors.

Checkpoint weights are bf16; the spec upcasts them exactly to fp32 and computes everything in fp32.

Input (pi05_libero, discrete_state_input=False so the robot state is NOT part of the prefix):
    views   = [base_0_rgb, left_wrist_0_rgb, right_wrist_0_rgb], uint8 [224, 224, 3] each. LIBERO has no right
              wrist camera: openpi feeds np.zeros_like(base) with image_mask False (pi0/pi0.5; pi0-FAST keeps it True).
    tokens  = PaliGemma sentencepiece ids of  BOS + prompt.strip() (with "_"/"\\n" -> " ") + "\\n",  right-padded to
              max_token_len (200) with id 0; tok_mask True on the real ids (13 for the fixture prompt).

1. Image normalisation: img = u8 / 255 * 2 - 1 (fp32, [-1, 1]), HWC -> CHW. No mean/std, no resize (224 already;
   openpi would resize_with_pad other sizes). The masked third view is all zeros -> all -1.0.
2. SigLIP So400m/14 (width 1152, 27 layers, 16 heads x 72, mlp 4304), per valid view, N = 256 patches:
       p   = patchify(img): [256, 588]; patch n = (row, col) = (n // 16, n % 16), vector order (c, kh, kw)
       x   = p W_patch^T + b_patch + pos_emb                      # == Conv2d(3, 1152, 14, stride 14); pos_emb [256, 1152]
       per layer:  h = LN1(x);  q, k, v = h Wq^T + bq, h Wk^T + bk, h Wv^T + bv    (all biased, 16 heads of 72)
                   x = x + softmax(q k^T / sqrt(72)) v  Wo^T + bo                  (bidirectional, no mask)
                   h = LN2(x);  x = x + gelu_tanh(h W1^T + b1) W2^T + b2
       x   = LN_post(x)                                            # LayerNorm eps 1e-6 everywhere (weight + bias)
   The SigLIP pooling head (`head.*`) is NOT used.
3. Projector: img_emb = x W_proj^T + b_proj  -> [256, 2048]. No 1/sqrt(2048) rescale (openpi drops PaliGemma's).
4. Language: lang_emb = E[tokens] * sqrt(2048), E = the tied embedding table (= lm_head.weight, [257152, 2048]).
   (Gemma's own sqrt(hidden) input normaliser is disabled in openpi's patched GemmaModel; this is the only one.)
5. Prefix sequence = [view0 (256), view1 (256), view2 (256), lang (200)] = 968 rows, pad mask = per-view image
   mask broadcast to its 256 rows, then tok_mask. All ar-masks are 0, so attention is fully BIDIRECTIONAL among
   valid rows; padded rows are never attended to. Positions are cumsum(pad) - 1, i.e. valid rows get 0..n_valid-1
   in order. Hence the pass is identical to running Gemma on only the valid rows, x = prefix[pad] [n_valid, 2048],
   at positions arange(n_valid); the spec does exactly that (and never embeds a masked view).
   Fixture: n_valid = 2 * 256 + 13 = 525.
6. Gemma 2B (width 2048, 18 layers, 8 q heads / 1 kv head, head_dim 256, mlp 16384, gelu-tanh, RoPE theta 1e4,
   rotate-half convention), no adaRMS in the prefix:
       rms(x, w) = x * rsqrt(mean(x^2) + 1e-6) * (1 + w)
       per layer i:  xn = rms(x, w_in);  q = rope(xn Wq^T) [8, n, 256];  K_i = rope(xn Wk^T);  V_i = xn Wv^T
                     x = x + (softmax(q K_i^T / 16) V_i) Wo^T            (one kv head shared by all 8 q heads)
                     xn = rms(x, w_post);  x = x + (gelu_tanh(xn Wg^T) * (xn Wu^T)) Wd^T
   rope(x, p) = x * cos(p f) + rotate_half(x) * sin(p f) with f = cat(inv, inv), inv_j = 1e4^(-2j/256), angles in
   fp32. openpi's PyTorch model holds inv as a buffer that model.to(bfloat16) rounds to bf16, so the deployed model
   (prefix K and the action expert's q/k alike) rotates with bf16-ROUNDED frequencies; rope_mode="openpi" (default)
   reproduces that, "exact" gives the fp32 table of the JAX model. Either way the decoder must use the same table.
   Output: K_i, V_i for i = 0..17 (K after RoPE, exactly as openpi's DynamicCache holds them).
   NOT needed by the decoder: layer 17's q/attention/o_proj/MLP (only its K/V projection is consumed), the final
   norm (model.norm) and lm_head; the 27-layer SigLIP output of masked views; padded token rows.

    # capture openpi intermediates (bf16, as deployed) and an fp32 openpi run for a tight check:
    cd /workspace/pi-fast-3060 && /workspace/openpi/.venv/bin/python -m engine.ref_prefix capture --frame 0 \\
        --out /workspace/results/prefix_frame0.pt
    /workspace/openpi/.venv/bin/python -m engine.ref_prefix capture --frame 0 --fp32 \\
        --out /workspace/results/prefix_frame0_fp32.pt
    # openpi's own bf16 noise floor (bf16 deployment vs fp32 eager openpi):
    /workspace/openpi/.venv/bin/python -m engine.ref_prefix compare /workspace/results/prefix_frame0.pt \\
        /workspace/results/prefix_frame0_fp32.pt
    # run the spec against a dump (and against the decoder dump's compacted kp/vp):
    /workspace/openpi/.venv/bin/python -m engine.ref_prefix check --dump /workspace/results/prefix_frame0.pt \\
        --dec /workspace/results/dec_frame0.pt

Against the fp32 dump the spec agrees to ~1e-5 abs on every stage and layer. Against the bf16 dump K/V cosines
are 0.9996-0.99997, exactly openpi-bf16 vs openpi-fp32 (`compare`), i.e. openpi's own bf16 rounding. Note openpi
runs SigLIP attention through SDPA on the first infer call (its sample_actions then flips the attention config
to eager, so later calls differ slightly); fp32 SDPA is not fp32-accurate on Blackwell, so --fp32 forces eager.
"""
from __future__ import annotations

import argparse
import dataclasses
import math

import torch
import torch.nn.functional as F


# SigLIP So400m/14 @ 224
IMG, PATCH = 224, 14
GRID = IMG // PATCH  # 16
NP = GRID * GRID  # 256 patches per view
VD, VL, VH, VFF = 1152, 27, 16, 4304
VHD = VD // VH  # 72
LN_EPS = 1e-6
# Gemma 2B
D, L, H, HD, FF = 2048, 18, 8, 256, 16384
RMS_EPS = 1e-6
VOCAB = 257152

CKPT = "/workspace/ckpt/pi05_libero_pytorch"
OBS = "/workspace/FlashRT/examples/thor/assets/pi05_libero.npz"
PROMPT = "pick up the black bowl and place it on the plate"

_PG = "paligemma_with_expert.paligemma."
_VT = _PG + "model.vision_tower.vision_model."
_LM = _PG + "model.language_model."


@dataclasses.dataclass
class PrefixWeights:
    """Raw (bf16) checkpoint tensors under short names; indexing returns an exact fp32 upcast."""

    w: dict[str, torch.Tensor]

    def __getitem__(self, k: str) -> torch.Tensor:
        return self.w[k].float()

    @classmethod
    def from_safetensors(cls, path: str, device: str = "cuda") -> "PrefixWeights":
        from safetensors import safe_open

        f = safe_open(path, "pt", device=device)
        w = {"patch.w": f.get_tensor(_VT + "embeddings.patch_embedding.weight").reshape(VD, 3 * PATCH * PATCH),
             "patch.b": f.get_tensor(_VT + "embeddings.patch_embedding.bias"),
             "pos": f.get_tensor(_VT + "embeddings.position_embedding.weight"),
             "post_ln.w": f.get_tensor(_VT + "post_layernorm.weight"),
             "post_ln.b": f.get_tensor(_VT + "post_layernorm.bias"),
             "proj.w": f.get_tensor(_PG + "model.multi_modal_projector.linear.weight"),
             "proj.b": f.get_tensor(_PG + "model.multi_modal_projector.linear.bias"),
             "embed": f.get_tensor(_PG + "lm_head.weight")}  # tied with language_model.embed_tokens
        for i in range(VL):
            p = f"{_VT}encoder.layers.{i}."
            for n in ("layer_norm1", "layer_norm2", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                      "self_attn.out_proj", "mlp.fc1", "mlp.fc2"):
                s = n.split(".")[-1]
                w[f"v{i}.{s}.w"], w[f"v{i}.{s}.b"] = f.get_tensor(p + n + ".weight"), f.get_tensor(p + n + ".bias")
        for i in range(L):
            p = f"{_LM}layers.{i}."
            for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                      "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                w[f"{i}.{n.split('.')[1]}"] = f.get_tensor(p + n + ".weight")
            for n in ("input_layernorm", "post_attention_layernorm"):
                w[f"{i}.{n}"] = f.get_tensor(p + n + ".weight")
        return cls(w)


def preprocess_image(img_u8: torch.Tensor) -> torch.Tensor:
    """uint8 [224, 224, 3] -> fp32 [3, 224, 224] in [-1, 1]."""
    assert img_u8.shape == (IMG, IMG, 3) and img_u8.dtype == torch.uint8, "only 224x224 inputs (no resize_with_pad)"
    return (img_u8.float() / 255.0 * 2.0 - 1.0).permute(2, 0, 1)


def patchify(img: torch.Tensor) -> torch.Tensor:
    """[3, 224, 224] -> [256, 588]; row n = patch (n // 16, n % 16), columns in (c, kh, kw) order."""
    return img.reshape(3, GRID, PATCH, GRID, PATCH).permute(1, 3, 0, 2, 4).reshape(NP, 3 * PATCH * PATCH)


def siglip(W: PrefixWeights, img: torch.Tensor) -> torch.Tensor:
    """[3, 224, 224] fp32 -> SigLIP last_hidden_state (after post-LN) [256, 1152]."""
    x = patchify(img) @ W["patch.w"].T + W["patch.b"] + W["pos"]
    for i in range(VL):
        h = F.layer_norm(x, (VD,), W[f"v{i}.layer_norm1.w"], W[f"v{i}.layer_norm1.b"], LN_EPS)
        q, k, v = ((h @ W[f"v{i}.{n}.w"].T + W[f"v{i}.{n}.b"]).view(NP, VH, VHD).transpose(0, 1)
                   for n in ("q_proj", "k_proj", "v_proj"))  # [16, 256, 72]
        a = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(VHD), -1) @ v
        x = x + a.transpose(0, 1).reshape(NP, VD) @ W[f"v{i}.out_proj.w"].T + W[f"v{i}.out_proj.b"]
        h = F.layer_norm(x, (VD,), W[f"v{i}.layer_norm2.w"], W[f"v{i}.layer_norm2.b"], LN_EPS)
        h = F.gelu(h @ W[f"v{i}.fc1.w"].T + W[f"v{i}.fc1.b"], approximate="tanh")
        x = x + h @ W[f"v{i}.fc2.w"].T + W[f"v{i}.fc2.b"]
    return F.layer_norm(x, (VD,), W["post_ln.w"], W["post_ln.b"], LN_EPS)


def project(W: PrefixWeights, x: torch.Tensor) -> torch.Tensor:
    return x @ W["proj.w"].T + W["proj.b"]  # [256, 2048]


def embed_tokens(W: PrefixWeights, tokens: torch.Tensor) -> torch.Tensor:
    return W.w["embed"][tokens].float() * math.sqrt(D)


def rope_inv_freq(mode: str = "openpi") -> torch.Tensor:
    """RoPE frequencies theta^(-2j/256), j = 0..127. "exact": fp32 (JAX openpi / training semantics).
    "openpi": the same values rounded to bf16 -- openpi's PyTorch port stores inv_freq as a module buffer and
    model.to(bfloat16) rounds it, so every K/q rotation in the deployed PyTorch model uses bf16-rounded frequencies
    (angle error up to ~1 rad at position 524 for j = 0). Computed on CPU like HF's rope init."""
    inv = 1.0 / 10000.0 ** (torch.arange(0, HD, 2, dtype=torch.int64).float() / HD)
    return inv.bfloat16().float() if mode == "openpi" else inv


def rope(x: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
    """Rotate-half RoPE on the last dim (256); x [..., n, 256], pos [n]. Angles in fp32: pos * inv."""
    ang = pos.float()[:, None] * inv.to(x.device)[None, :]
    cos, sin = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)
    x1, x2 = x[..., : HD // 2], x[..., HD // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


def rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + RMS_EPS) * (1 + w)


def gemma_prefix(W: PrefixWeights, x: torch.Tensor, rope_mode: str = "openpi"):
    """x: [n, 2048] valid prefix rows (positions 0..n-1, bidirectional) -> per-layer K (roped), V [n, 256]."""
    n = x.shape[0]
    pos = torch.arange(n, device=x.device)
    inv = rope_inv_freq(rope_mode)
    ks, vs = [], []
    for i in range(L):
        xn = rms(x, W[f"{i}.input_layernorm"])
        k = rope(xn @ W[f"{i}.k_proj"].T, pos, inv)
        v = xn @ W[f"{i}.v_proj"].T
        ks.append(k)
        vs.append(v)
        if i == L - 1:
            break  # the decoder only reads the last layer's K/V
        q = rope((xn @ W[f"{i}.q_proj"].T).view(n, H, HD).transpose(0, 1), pos, inv)  # [8, n, 256]
        a = torch.softmax(q @ k.T / math.sqrt(HD), -1) @ v  # [8, n, 256]
        x = x + a.transpose(0, 1).reshape(n, H * HD) @ W[f"{i}.o_proj"].T
        xn = rms(x, W[f"{i}.post_attention_layernorm"])
        x = x + (F.gelu(xn @ W[f"{i}.gate_proj"].T, approximate="tanh") * (xn @ W[f"{i}.up_proj"].T)) @ W[f"{i}.down_proj"].T
    return ks, vs


def prefix_kv(W: PrefixWeights, views_u8: list[torch.Tensor], view_masks: list[bool], tokens: torch.Tensor,
              tok_mask: torch.Tensor, rope_mode: str = "openpi"):
    """Raw input -> (kp, vp, n_valid, x): per-layer compacted prefix K/V lists, and the valid prefix embedding x."""
    rows = [project(W, siglip(W, preprocess_image(im))) for im, m in zip(views_u8, view_masks) if m]
    rows.append(embed_tokens(W, tokens[tok_mask.bool()]))
    x = torch.cat(rows)
    kp, vp = gemma_prefix(W, x, rope_mode)
    return kp, vp, x.shape[0], x


# ----------------------------------------------------------------------------------------------- openpi capture


def capture(a) -> None:
    import numpy as np
    from openpi.policies import policy_config
    from openpi.training import config as _config

    cfg = _config.get_config(a.config)
    cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, pytorch_compile_mode=None))
    policy = policy_config.create_trained_policy(cfg, a.ckpt, pytorch_device="cuda:0")
    model = policy._model  # noqa: SLF001
    if a.fp32:  # tight oracle: openpi's own code with every parameter in fp32 and no TF32
        model.paligemma_with_expert.to_bfloat16_for_selected_params("float32")
        model.float()
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    pwe = model.paligemma_with_expert
    pg = pwe.paligemma
    if a.fp32:  # fp32 SDPA (the vision tower's default on the first call) is far from fp32-exact on Blackwell
        pg.model.vision_tower.config._attn_implementation = "eager"  # noqa: SLF001
    cap: dict = {"vis_out": [], "img_emb": []}

    orig_pre = model._preprocess_observation  # noqa: SLF001

    def pre_hook(observation, *, train=True):
        out = orig_pre(observation, train=train)
        images, img_masks, toks, tmask, _ = out
        cap["images"] = [im[0].detach().float().cpu() for im in images]
        cap["img_masks"] = [bool(m[0]) for m in img_masks]
        cap["tokens"], cap["tok_mask"] = toks[0].cpu(), tmask[0].bool().cpu()
        return out

    orig_embed_image = pwe.embed_image

    def embed_image_hook(img):
        cap["vision_attn_at_call"] = pg.model.vision_tower.config._attn_implementation  # noqa: SLF001
        e = orig_embed_image(img)
        cap["img_emb"].append(e[0].detach().cpu())
        return e

    vt_handle = pg.model.vision_tower.register_forward_hook(
        lambda _m, _i, o: cap["vis_out"].append(o.last_hidden_state[0].detach().cpu()))

    orig_embed_prefix = model.embed_prefix

    def embed_prefix_hook(*args):
        embs, pad, att = orig_embed_prefix(*args)
        cap["prefix_emb"], cap["pad"], cap["att"] = embs[0].detach().cpu(), pad[0].cpu(), att[0].cpu()
        return embs, pad, att

    orig_denoise = model.denoise_step

    def denoise_hook(state, pad, kv, x_t, t):
        if "kp" not in cap:
            keep = pad[0].bool()
            ks, vs = [], []
            for i in range(L):
                k, v = (kv.layers[i].keys, kv.layers[i].values) if hasattr(kv, "layers") else kv[i]
                ks.append(k[0, 0, : keep.numel()][keep].detach().cpu())
                vs.append(v[0, 0, : keep.numel()][keep].detach().cpu())
            cap["kp"], cap["vp"], cap["n_valid"] = ks, vs, int(keep.sum())
        return orig_denoise(state, pad, kv, x_t, t)

    model._preprocess_observation = pre_hook  # noqa: SLF001
    pwe.embed_image = embed_image_hook
    model.embed_prefix = embed_prefix_hook
    model.denoise_step = denoise_hook

    d = np.load(a.obs)
    i = a.frame
    base, wrist = d[f"img_{i}"], d[f"wrist_{i}"]
    obs = {"observation/image": base, "observation/wrist_image": wrist, "observation/state": d[f"state_{i}"],
           "prompt": a.prompt}
    noise = np.random.default_rng(2026 + i).standard_normal((cfg.model.action_horizon, cfg.model.action_dim))
    with torch.no_grad():
        policy.infer(obs, noise=noise.astype(np.float32))
    vt_handle.remove()

    vc, tc = pg.config.vision_config, pg.config.text_config
    lm = pg.model.language_model
    cap["config"] = {
        "vision": dict(hidden=vc.hidden_size, layers=vc.num_hidden_layers, heads=vc.num_attention_heads,
                       ff=vc.intermediate_size, patch=vc.patch_size, image=vc.image_size, eps=vc.layer_norm_eps,
                       act=vc.hidden_act, proj=vc.projection_dim, attn=vc._attn_implementation),  # noqa: SLF001
        "text": dict(hidden=tc.hidden_size, layers=tc.num_hidden_layers, heads=tc.num_attention_heads,
                     kv_heads=tc.num_key_value_heads, head_dim=tc.head_dim, ff=tc.intermediate_size,
                     eps=tc.rms_norm_eps, theta=tc.rope_theta, act=tc.hidden_activation,
                     attn=tc._attn_implementation),  # noqa: SLF001
        "embed_tied": bool(lm.embed_tokens.weight.data_ptr() == pg.lm_head.weight.data_ptr()
                           or torch.equal(lm.embed_tokens.weight, pg.lm_head.weight)),
        "dtype": str(pg.model.language_model.layers[0].self_attn.q_proj.weight.dtype),
        "rope_inv_freq": lm.rotary_emb.inv_freq.detach().float().cpu(),
        "rope_inv_freq_dtype": str(lm.rotary_emb.inv_freq.dtype),
    }
    cap.update(frame=i, prompt=a.prompt,
               raw_images=[torch.from_numpy(base.copy()), torch.from_numpy(wrist.copy()),
                           torch.zeros_like(torch.from_numpy(base))])
    cap["config"]["vision_attn_at_call"] = cap.pop("vision_attn_at_call")
    print("config", {k: v for k, v in cap["config"].items() if k != "rope_inv_freq"})
    print(f"views {len(cap['img_emb'])} masks {cap['img_masks']} tokens {int(cap['tok_mask'].sum())}/"
          f"{cap['tokens'].numel()} prefix {tuple(cap['prefix_emb'].shape)} n_valid {cap['n_valid']}")
    torch.save(cap, a.out)
    print("dumped", a.out)


# ----------------------------------------------------------------------------------------------- check


def _cmp(name: str, mine: torch.Tensor, ref: torch.Tensor) -> float:
    m, r = mine.float().flatten(), ref.float().to(mine.device).flatten()
    cos = F.cosine_similarity(m, r, dim=0).item()
    err = (m - r).abs().max().item()
    print(f"  {name:28s} cos {cos:.7f}  max|err| {err:10.4g}  max|ref| {r.abs().max().item():10.4g}")
    return cos


def _cmp_kv(tag: str, kp, vp, rk, rv) -> None:
    worst = (2.0, None)
    for i in range(L):
        ck = F.cosine_similarity(kp[i].flatten(), rk[i].float().cuda().flatten(), dim=0).item()
        cv = F.cosine_similarity(vp[i].flatten(), rv[i].float().cuda().flatten(), dim=0).item()
        rowk = F.cosine_similarity(kp[i], rk[i].float().cuda(), dim=1).min().item()
        rowv = F.cosine_similarity(vp[i], rv[i].float().cuda(), dim=1).min().item()
        ek = (kp[i] - rk[i].float().cuda()).abs().max().item()
        ev = (vp[i] - rv[i].float().cuda()).abs().max().item()
        print(f"  {tag} L{i:02d}  K cos {ck:.7f} (min row {rowk:.5f}) max|err| {ek:8.4g}   "
              f"V cos {cv:.7f} (min row {rowv:.5f}) max|err| {ev:8.4g}")
        worst = min(worst, (min(ck, cv), i))
    print(f"  {tag} worst layer L{worst[1]:02d} cos {worst[0]:.7f}")


def check(a) -> None:
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    d = torch.load(a.dump, weights_only=False)
    c = d["config"]
    v, t = c["vision"], c["text"]
    assert (v["hidden"], v["layers"], v["heads"], v["ff"], v["patch"], v["image"], v["proj"]) == (
        VD, VL, VH, VFF, PATCH, IMG, D), v
    assert (t["hidden"], t["layers"], t["heads"], t["kv_heads"], t["head_dim"], t["ff"]) == (D, L, H, 1, HD, FF), t
    assert v["eps"] == LN_EPS and t["eps"] == RMS_EPS and t["theta"] == 10000.0 and c["embed_tied"], c
    assert v["act"] == "gelu_pytorch_tanh" and t["act"] == "gelu_pytorch_tanh", c
    if "rope_inv_freq" in c:
        print(f"openpi rope inv_freq buffer dtype {c['rope_inv_freq_dtype']}; equals bf16-rounded table: "
              f"{torch.equal(c['rope_inv_freq'], rope_inv_freq('openpi'))}, equals exact fp32 table: "
              f"{torch.equal(c['rope_inv_freq'], rope_inv_freq('exact'))}")
    print(f"dump {a.dump}: frame {d['frame']} openpi dtype {c['dtype']} n_valid {d['n_valid']} masks {d['img_masks']}"
          f" rope {a.rope}")

    W = PrefixWeights.from_safetensors(a.ckpt + "/model.safetensors")
    raw = [r.cuda() for r in d["raw_images"]]
    toks, tmask = d["tokens"].cuda(), d["tok_mask"].cuda()
    with torch.no_grad():
        print("stage 1: image normalisation (raw uint8 -> [-1, 1])")
        imgs = [preprocess_image(r) for r in raw]
        for j in range(3):
            _cmp(f"view{j} pixels", imgs[j], d["images"][j])
        print("stage 2/3: SigLIP last_hidden_state and projected image embedding, per view (all 3, incl. masked)")
        img_emb = []
        for j in range(3):
            vo = siglip(W, imgs[j])
            _cmp(f"view{j} siglip out", vo, d["vis_out"][j])
            img_emb.append(project(W, vo))
            _cmp(f"view{j} image emb", img_emb[j], d["img_emb"][j])
        print("stage 4/5: language embedding and full prefix embedding (valid rows)")
        lang = embed_tokens(W, toks)
        n_img = 3 * NP
        _cmp("lang emb (valid tokens)", lang[tmask], d["prefix_emb"][n_img:][d["tok_mask"]])
        pad = torch.cat([torch.full((NP,), m, dtype=torch.bool) for m in d["img_masks"]] + [d["tok_mask"]])
        assert torch.equal(pad, d["pad"].bool()), "pad mask semantics differ"
        kp, vp, n_valid, x = prefix_kv(W, raw, d["img_masks"], toks, tmask, a.rope)
        assert n_valid == d["n_valid"], (n_valid, d["n_valid"])
        _cmp("prefix emb (valid rows)", x, d["prefix_emb"][pad])
        print("stage 6a: Gemma K/V, spec end-to-end from raw input vs openpi cache")
        _cmp_kv("e2e", kp, vp, d["kp"], d["vp"])
        print("stage 6b: Gemma K/V, spec Gemma fed openpi's own prefix embedding (isolates the LM pass)")
        kp2, vp2 = gemma_prefix(W, d["prefix_emb"][pad].float().cuda(), a.rope)
        _cmp_kv("lm ", kp2, vp2, d["kp"], d["vp"])
        if a.dec:
            dd = torch.load(a.dec, weights_only=False)
            print(f"stage 7: e2e K/V vs decoder dump {a.dec} (n_valid {dd['n_valid']})")
            assert dd["n_valid"] == n_valid
            _cmp_kv("dec", kp, vp, dd["kp"], dd["vp"])


def compare(a) -> None:
    """K/V of two openpi dumps against each other (e.g. bf16 deployment vs fp32 eager: openpi's own noise floor)."""
    da, db = torch.load(a.a, weights_only=False), torch.load(a.b, weights_only=False)
    print(f"{a.a} ({da['config']['dtype']}) vs {a.b} ({db['config']['dtype']})")
    _cmp_kv("a-b", [k.float().cuda() for k in da["kp"]], [v.float().cuda() for v in da["vp"]], db["kp"], db["vp"])


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture", help="run openpi on a fixture frame and dump its prefix intermediates")
    c.add_argument("--config", default="pi05_libero")
    c.add_argument("--ckpt", default=CKPT)
    c.add_argument("--obs", default=OBS)
    c.add_argument("--frame", type=int, default=0)
    c.add_argument("--prompt", default=PROMPT)
    c.add_argument("--fp32", action="store_true", help="openpi with all params fp32, no TF32, eager vision attention")
    c.add_argument("--out", required=True)
    k = sub.add_parser("check", help="run the spec on a dump's raw input and compare every stage")
    k.add_argument("--dump", required=True)
    k.add_argument("--ckpt", default=CKPT)
    k.add_argument("--rope", default="openpi", choices=["openpi", "exact"], help="RoPE frequency table")
    k.add_argument("--dec", default=None, help="optional decoder dump (dec_frameN.pt) with openpi's kp/vp")
    m = sub.add_parser("compare", help="compare the K/V of two openpi dumps")
    m.add_argument("a")
    m.add_argument("b")
    a = ap.parse_args()
    {"capture": capture, "check": check, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()
