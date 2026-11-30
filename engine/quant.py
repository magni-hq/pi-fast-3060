"""Integer quantization helpers shared by the engine and its tests (torch, on device)."""
from __future__ import annotations

import ctypes

import torch

from .lib import check, lib, ptr, stream

EPI_F16, EPI_RESID, EPI_GELU_Q8, EPI_GEGLU_Q8 = 0, 1, 2, 3


def quant_weight_int8(w: torch.Tensor):
    """w [N, K] float -> (int8 [N, K], per-output-channel scale [N] f32), symmetric round-to-nearest."""
    s = w.abs().amax(1).clamp_min(1e-12) / 127.0
    q = torch.round(w / s[:, None]).clamp(-127, 127).to(torch.int8)
    return q.contiguous(), s.float().contiguous()


def quant_act_int8(x: torch.Tensor, group: int, mp: int | None = None):
    """x [M, K] -> (int8 [Mp, K], scales [K/group, Mp]) with per-(row, group) absmax scales; rows >= M are zero."""
    m, k = x.shape
    mp = mp or m
    xg = x.float().reshape(m, k // group, group)
    s = xg.abs().amax(-1).clamp_min(1e-30) / 127.0  # [M, G]
    q = torch.round(xg / s[..., None]).clamp(-127, 127).to(torch.int8).reshape(m, k)
    qp = torch.zeros(mp, k, dtype=torch.int8, device=x.device)
    qp[:m] = q
    sp = torch.zeros(k // group, mp, device=x.device)
    sp[:, :m] = s.T
    return qp, sp.contiguous()


def dequant_act(q: torch.Tensor, s: torch.Tensor, group: int) -> torch.Tensor:
    mp, k = q.shape
    return (q.float().reshape(mp, k // group, group) * s.T[..., None]).reshape(mp, k)


def igemm(a_q, a_s, w_q, w_s, out, epi=EPI_F16, bias=None, out_scale=None, group=128, bits=8):
    mp, kb = a_q.shape
    n = w_q.shape[0]
    k = kb * (8 // bits)
    check(lib("igemm").pf_igemm(bits, group, epi, ptr(a_q), ptr(a_s), ptr(w_q), ptr(w_s), ptr(bias), ptr(out),
                                ptr(out_scale), mp, n, k, stream()), "igemm")


def norm_quant(mode, x, w, b, out, scale, m, group=128, eps=1e-6):
    mp, k = out.shape
    check(lib("igemm").pf_norm_quant(mode, group, ptr(x), ptr(w), ptr(b), ptr(out), ptr(scale), m, mp, k,
                                     ctypes.c_float(eps), stream()), "norm_quant")
