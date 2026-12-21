"""pi0.5 prefix on SM86: SigLIP So400m (2 views) -> projector -> Gemma-2B prefix pass writing the decoder's K/V cache.

Linear layers are integer GEMMs (csrc/igemm.cu) with dynamic per-(row, group) activation scales produced by the
preceding norm / epilogue and per-output-channel weight scales:
  * attention projections (SigLIP qkv/out, Gemma qkv/o) and the projector: W8A8, 128-element groups;
  * MLPs (SigLIP fc1/fc2, Gemma gate/up/down): W4A4, both operands rotated by a 64-block Hadamard along K
    (folded into the weights offline, applied to activations by the producing norm / gelu epilogue), 64-element
    activation groups, MSE-clipped per-channel int4 weights.
Residual streams are fp32.
"""
from __future__ import annotations

import ctypes
import math

import torch

from .lib import check, lib, ptr, stream
from .quant import (EPI_F16, EPI_GEGLU_Q4, EPI_GELU_Q4, EPI_RESID, igemm, norm_quant, norm_quant4, quant_weight_int4,
                    quant_weight_int8)

VD, VL, VFF, VFFP = 1152, 27, 4304, 4352
VDP = 1280  # SigLIP width padded to the 256-element int4 k-tile (fc1 input)
D, L, FF = 2048, 18, 16384
NP = 256
SMP = 576  # SigLIP rows padded (2 x 256 tokens -> 576): see Prefix buffers
_env = __import__("os").environ.get
FC1_ROW = _env("PF_FC1_ROW", "1") == "1"  # SigLIP fc1: per-row act scale + Hadamard-128
GQKV4 = _env("PF_GQKV4", "0") == "1"  # Gemma QKV: int4, per-row act scale + Hadamard-2048 (else W8A8)
SQKV4 = _env("PF_SQKV4", "0") == "1"  # SigLIP QKV: int4, act groups of 64 + Hadamard-64 (else W8A8)
SO4 = _env("PF_SO4", "0") == "1"  # SigLIP attention out-proj: int4, act groups of 64 + Hadamard-64 (else W8A8)
GO4 = _env("PF_GO4", "0") == "1"  # Gemma attention out-proj: int4, act groups of 64 + Hadamard-64 (else W8A8)
FC1_BIG = __import__("os").environ.get("PF_FC1_BIG", "1") == "1"  # SigLIP fc1 on 192-row 12x1 tiles
GU_ROW = __import__("os").environ.get("PF_GU_ROW", "1") == "1"  # gate/up: per-row act scale + Hadamard-2048
ATT_SPLITS = int(__import__("os").environ.get("PF_ATT_SPLITS", "1"))  # Gemma attention key split (1: off, fastest)

_PG = "paligemma_with_expert.paligemma."
_VT = _PG + "model.vision_tower.vision_model."
_LM = _PG + "model.language_model."


class Lin4:
    """int4 (Hadamard-64 rotated) weight [N, Kp/2] + per-channel scale + optional fp32 bias."""

    def __init__(self, w: torch.Tensor, b: torch.Tensor | None = None, n_pad: int | None = None,
                 k_pad: int | None = None, row_scale: bool | int = False):
        w = w.float()
        n, k = w.shape
        if n_pad and n_pad > n or k_pad and k_pad > k:
            wp = torch.zeros(n_pad or n, k_pad or k, device=w.device)
            wp[:n, :k] = w
            w = wp
        # row_scale: activations Hadamard-rotated (True: whole row; int: blocks of that size) with one scale per row:
        # no per-group fold in the GEMM
        self.group = 0 if row_scale else 64
        had = (row_scale if row_scale is not True else "full") if row_scale else True
        self.q, self.s = quant_weight_int4(w, hadamard=had)
        self.b = None
        if b is not None:
            self.b = torch.zeros(w.shape[0], device=w.device)
            self.b[:n] = b.float()

    def __call__(self, a, a_s, out, epi, out_scale=None, m_valid=None, m_tile=None):
        igemm(a, a_s, self.q, self.s, out, epi, bias=self.b, out_scale=out_scale, group=self.group, bits=4,
              m_valid=m_valid, m_tile=m_tile)


class Lin:
    """int8 weight [N, K] + per-channel scale + optional fp32 bias."""

    def __init__(self, w: torch.Tensor, b: torch.Tensor | None = None, n_pad: int | None = None,
                 k_pad: int | None = None):
        w = w.float()
        n, k = w.shape
        if n_pad and n_pad > n or k_pad and k_pad > k:
            wp = torch.zeros(n_pad or n, k_pad or k, device=w.device)
            wp[:n, :k] = w
            w = wp
        self.q, self.s = quant_weight_int8(w)
        self.b = None
        if b is not None:
            self.b = torch.zeros(w.shape[0], device=w.device)
            self.b[:n] = b.float()
        self.n = w.shape[0]

    def __call__(self, a, a_s, out, epi, out_scale=None, group=128, m_valid=None, m_tile=None):
        igemm(a, a_s, self.q, self.s, out, epi, bias=self.b, out_scale=out_scale, group=group, m_valid=m_valid,
              m_tile=m_tile)


def rope_interleave(w: torch.Tensor) -> torch.Tensor:
    """Rows of the fused q|k|v weight [2560, K] for EPI_ROPE: within each 256-row head block, n8 row groups
    alternate dims d..d+7 and d+128..d+135."""
    b = w.reshape(10, 2, 16, 8, -1)  # [head block, half, pair, 8, K]
    return b.permute(0, 2, 1, 3, 4).reshape(2560, -1)


def geglu_interleave(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Rows for EPI_GEGLU_Q8: per 128-row N tile, each warp's 32 rows are [g f..f+7, u f..f+7, g f+8.., u f+8..]
    with f = tile * 64 + warp * 16."""
    ff = gate.shape[0]
    g = gate.reshape(ff // 8, 8, -1)
    u = up.reshape(ff // 8, 8, -1)
    return torch.stack([g, u], 1).reshape(2 * ff, -1)


class Prefix:
    def __init__(self, ckpt: str, n_rows: int, kc: torch.Tensor, vc: torch.Tensor):
        """n_rows: prefix rows = 512 image tokens + (padded) prompt tokens. kc/vc: decoder K/V cache [18, nk, 256]."""
        from safetensors import safe_open

        dev = "cuda"
        self.lib = lib("attn")
        self.n_rows = n_rows
        self.mp = (n_rows + 191) // 192 * 192  # 192-row GEMM tiles (525..560 rows -> 576)
        self.n_keys = n_rows
        self.kc, self.vc = kc, vc
        f = safe_open(ckpt + "/model.safetensors", "pt", device=dev)
        g = f.get_tensor
        # ---- vision
        self.patch_w = g(_VT + "embeddings.patch_embedding.weight").reshape(VD, 588).half().contiguous()
        self.patch_b = g(_VT + "embeddings.patch_embedding.bias").float()
        self.pos = g(_VT + "embeddings.position_embedding.weight").float()
        self.post_ln = (g(_VT + "post_layernorm.weight").float(), g(_VT + "post_layernorm.bias").float())
        self.vis = []
        for i in range(VL):
            p = f"{_VT}encoder.layers.{i}."
            gw = lambda n: g(p + n + ".weight")  # noqa: E731
            gb = lambda n: g(p + n + ".bias")  # noqa: E731
            self.vis.append({
                "ln1": (gw("layer_norm1").float(), gb("layer_norm1").float()),
                "ln2": (gw("layer_norm2").float(), gb("layer_norm2").float()),
                "qkv": (Lin4 if SQKV4 else Lin)(
                    torch.cat([gw("self_attn.q_proj"), gw("self_attn.k_proj"), gw("self_attn.v_proj")]),
                    torch.cat([gb("self_attn.q_proj"), gb("self_attn.k_proj"), gb("self_attn.v_proj")]),
                    **({"k_pad": VDP} if SQKV4 else {})),
                "o": (Lin4(gw("self_attn.out_proj"), gb("self_attn.out_proj"), k_pad=VDP) if SO4 else
                      Lin(gw("self_attn.out_proj"), gb("self_attn.out_proj"))),
                "fc1": Lin4(gw("mlp.fc1"), gb("mlp.fc1"), n_pad=VFFP, k_pad=VDP, row_scale=128 if FC1_ROW else False),
                "fc2": Lin4(gw("mlp.fc2"), gb("mlp.fc2"), k_pad=VFFP),
            })
        self.proj = Lin(g(_PG + "model.multi_modal_projector.linear.weight"),
                        g(_PG + "model.multi_modal_projector.linear.bias"))
        # ---- language model
        self.lm = []
        for i in range(L):
            p = f"{_LM}layers.{i}."
            gw = lambda n: g(p + n + ".weight")  # noqa: E731
            d = {"ln_in": g(p + "input_layernorm.weight").float(),
                 "qkv": (Lin4(rope_interleave(torch.cat([gw("self_attn.q_proj"), gw("self_attn.k_proj"),
                                                         gw("self_attn.v_proj")])), row_scale=True) if GQKV4 else
                         Lin(rope_interleave(torch.cat([gw("self_attn.q_proj"), gw("self_attn.k_proj"),
                                                        gw("self_attn.v_proj")]))))}
            if i < L - 1:  # the decoder only reads layer 17's K/V
                d["ln_post"] = g(p + "post_attention_layernorm.weight").float()
                d["o"] = Lin4(gw("self_attn.o_proj")) if GO4 else Lin(gw("self_attn.o_proj"))
                d["gu"] = Lin4(geglu_interleave(gw("mlp.gate_proj"), gw("mlp.up_proj")), row_scale=GU_ROW)
                d["down"] = Lin4(gw("mlp.down_proj"))
            self.lm.append(d)
            torch.cuda.empty_cache()
        self._ckpt = ckpt
        # noise-floor test only: scale every weight scale by (1 + ~1e-7 x random), far below any kernel difference
        seed = int(__import__("os").environ.get("PF_PERTURB", "0"))
        if seed:
            gen = torch.Generator(device=dev).manual_seed(seed)
            for d in self.vis + self.lm + [{"proj": self.proj}]:
                for v in d.values():
                    if isinstance(v, (Lin, Lin4)):
                        v.s.mul_(1 + 1e-7 * torch.randn(v.s.shape, generator=gen, device=dev))
        # ---- buffers
        i8, f16, f32 = torch.int8, torch.float16, torch.float32
        mp = self.mp
        self.imgs = torch.zeros(2, 224, 224, 3, dtype=torch.uint8, device=dev)
        # SigLIP activations are padded to SMP = 576 rows (zeros): fc2 and the attention output projection then run
        # as 27 tiles of 192 rows (one wave on 28 SMs) instead of 36 of 128 (two); the others tile 512 rows by 128
        smp = SMP
        self.vx = torch.zeros(smp, VD, dtype=f32, device=dev)
        self.s_a = torch.zeros(smp, VD, dtype=i8, device=dev)
        self.s_as = torch.zeros(VD // 128, smp, dtype=f32, device=dev)
        self.s_qkv = torch.zeros(512, 3 * VD, dtype=f16, device=dev)
        self.s_att = torch.zeros(512, VD, dtype=f16, device=dev)
        u8 = torch.uint8
        self.s_a4 = torch.zeros(smp, VDP // 2, dtype=u8, device=dev)
        self.s_a4s = torch.zeros(VDP // 64, smp, dtype=f32, device=dev)
        self.s_a4r = torch.zeros(smp, dtype=f32, device=dev)  # per-row scale (FC1_ROW)
        self.s_h = torch.zeros(smp, VFFP // 2, dtype=u8, device=dev)
        self.s_hs = torch.zeros(VFFP // 64, smp, dtype=f32, device=dev)
        self.x = torch.zeros(mp, D, dtype=f32, device=dev)
        self.a = torch.zeros(mp, D, dtype=i8, device=dev)
        self.a_s = torch.zeros(D // 128, mp, dtype=f32, device=dev)
        self.qkv = torch.zeros(mp, 2560, dtype=f16, device=dev)
        self.q = torch.zeros(mp, D, dtype=f16, device=dev)
        self.att = torch.zeros(mp, D, dtype=f16, device=dev)
        self.a4 = torch.zeros(mp, D // 2, dtype=u8, device=dev)
        self.a4s = torch.zeros(D // 64, mp, dtype=f32, device=dev)
        self.a4r = torch.zeros(mp, dtype=f32, device=dev)  # per-row scale (GU_ROW)
        self.h = torch.zeros(mp, FF // 2, dtype=u8, device=dev)
        self.hs = torch.zeros(FF // 64, mp, dtype=f32, device=dev)
        self.lang = torch.zeros(mp - 512, D, dtype=f32, device=dev)
        inv = 1.0 / 10000.0 ** (torch.arange(0, 256, 2, dtype=torch.float32) / 256)
        ang = torch.arange(mp).float()[:, None] * inv[None, :]
        self.rope_cs = torch.stack([ang.cos(), ang.sin()], -1).to(dev).contiguous()
        # Gemma attention key split: partial outputs, (m, l) and per-token-tile arrival counters
        self.att_splits = ATT_SPLITS
        nb = mp // 16
        self.att_po = torch.zeros(self.att_splits * nb * 8 * 16 * 256, dtype=f16, device=dev)
        self.att_ml = torch.zeros(self.att_splits * nb * 8 * 16 * 2, dtype=f32, device=dev)
        self.att_cnt = torch.zeros(nb, dtype=torch.int32, device=dev)

    def set_prompt(self, tokens: torch.Tensor, n_valid_tokens: int):
        """tokens: padded prompt ids [n_rows - 512] (CPU). Only the prompt's embedding rows are ever read."""
        from safetensors import safe_open

        f = safe_open(self._ckpt + "/model.safetensors", "pt", device="cpu")
        sl = f.get_slice(_PG + "lm_head.weight")
        rows = torch.stack([sl[int(t): int(t) + 1][0] for t in tokens.tolist()]).float() * math.sqrt(D)
        self.lang.zero_()
        self.lang[: rows.shape[0]] = rows.cuda()
        self.n_keys = 512 + n_valid_tokens

    # ------------------------------------------------------------------------------------------------ forward
    def vision(self):
        st = stream()
        img = self.imgs.float() / 255.0 * 2.0 - 1.0  # [2, 224, 224, 3]
        p = img.reshape(2, 16, 14, 16, 14, 3).permute(0, 1, 3, 5, 2, 4).reshape(512, 588).half()
        self.vx[:512].copy_((p @ self.patch_w.T).float() + self.patch_b + self.pos.repeat(2, 1))
        for w in self.vis:
            if SQKV4:
                norm_quant4(0, self.vx, w["ln1"][0], w["ln1"][1], self.s_a4, self.s_a4s, 512)
                w["qkv"](self.s_a4, self.s_a4s, self.s_qkv, EPI_F16, m_tile=512)
            else:
                norm_quant(0, self.vx, w["ln1"][0], w["ln1"][1], self.s_a, self.s_as, 512)
                w["qkv"](self.s_a, self.s_as, self.s_qkv, EPI_F16, m_tile=512)
            check(self.lib.pf_siglip_attn(ptr(self.s_qkv), ptr(self.s_att), st), "siglip_attn")
            if SO4:
                norm_quant4(2, self.s_att, None, None, self.s_a4, self.s_a4s, 512)
                w["o"](self.s_a4, self.s_a4s, self.vx, EPI_RESID, m_valid=512)
            else:
                norm_quant(2, self.s_att, None, None, self.s_a, self.s_as, 512)
                w["o"](self.s_a, self.s_as, self.vx, EPI_RESID, m_valid=512)
            if FC1_ROW:
                norm_quant4(0, self.vx, w["ln2"][0], w["ln2"][1], self.s_a4, self.s_a4r, 512, hb=128)
                w["fc1"](self.s_a4, self.s_a4r, self.s_h, EPI_GELU_Q4, out_scale=self.s_hs,
                         m_tile=None if FC1_BIG else 512, m_valid=512)
            else:
                norm_quant4(0, self.vx, w["ln2"][0], w["ln2"][1], self.s_a4, self.s_a4s, 512)
                w["fc1"](self.s_a4, self.s_a4s, self.s_h, EPI_GELU_Q4, out_scale=self.s_hs,
                         m_tile=None if FC1_BIG else 512, m_valid=512)
            w["fc2"](self.s_h, self.s_hs, self.vx, EPI_RESID, m_valid=512)
        norm_quant(0, self.vx, self.post_ln[0], self.post_ln[1], self.s_a, self.s_as, 512)
        self.x[:512].zero_()
        self.proj(self.s_a, self.s_as, self.x, EPI_RESID, m_tile=512)  # writes rows [0, 512) of the Gemma residual

    def gemma(self):
        st = stream()
        self.x[512:].copy_(self.lang)
        n, mp = self.n_rows, self.mp
        for i, w in enumerate(self.lm):
            if GQKV4:
                norm_quant4(1, self.x, w["ln_in"], None, self.a4, self.a4r, n, hb=2048)
                qa, qs = self.a4, self.a4r
            else:
                norm_quant(1, self.x, w["ln_in"], None, self.a, self.a_s, n)
                qa, qs = self.a, self.a_s
            check(lib("igemm").pf_igemm_rope(ptr(qa), ptr(qs), ptr(w["qkv"].q), ptr(w["qkv"].s), ptr(self.q),
                                             ptr(self.kc[i]), ptr(self.vc[i]), ptr(self.rope_cs), mp, 2560, D, n,
                                             4 if GQKV4 else 8, st),
                  "qkv+rope")
            if i == L - 1:
                break
            oa, osc = (self.a4, self.a4s) if GO4 else (self.a, self.a_s)
            check(self.lib.pf_gemma_attn2(ptr(self.q), ptr(self.kc[i]), ptr(self.vc[i]), ptr(oa), ptr(osc), n,
                                          self.n_keys, mp, self.att_splits, ptr(self.att_po), ptr(self.att_ml),
                                          ptr(self.att_cnt), 4 if GO4 else 8, st), "gemma_attn2")  # O-proj input
            w["o"](oa, osc, self.x, EPI_RESID, m_valid=n)
            if GU_ROW:
                norm_quant4(1, self.x, w["ln_post"], None, self.a4, self.a4r, n, hb=2048)
                w["gu"](self.a4, self.a4r, self.h, EPI_GEGLU_Q4, out_scale=self.hs, m_valid=n)
            else:
                norm_quant4(1, self.x, w["ln_post"], None, self.a4, self.a4s, n)
                w["gu"](self.a4, self.a4s, self.h, EPI_GEGLU_Q4, out_scale=self.hs, m_valid=n)
            w["down"](self.h, self.hs, self.x, EPI_RESID, m_valid=n)

    def __call__(self):
        self.vision()
        self.gemma()
