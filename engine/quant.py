"""Integer quantization helpers shared by the engine and its tests (torch, on device)."""
from __future__ import annotations

import ctypes
import math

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


def igemm(a_q, a_s, w_q, w_s, out, epi=EPI_F16, bias=None, out_scale=None, group=128, bits=8, m_valid=None, m_tile=None):
    mp, kb = a_q.shape
    n = w_q.shape[0]
    k = kb * (8 // bits)
    check(lib("igemm").pf_igemm(bits, group, epi, ptr(a_q), ptr(a_s), ptr(w_q), ptr(w_s), ptr(bias), ptr(out),
                                ptr(out_scale), mp, n, k, m_valid or mp, m_tile or 0, stream()), "igemm")


def norm_quant(mode, x, w, b, out, scale, m, group=128, eps=1e-6):
    mp, k = out.shape
    check(lib("igemm").pf_norm_quant(mode, group, ptr(x), ptr(w), ptr(b), ptr(out), ptr(scale), m, mp, k,
                                     ctypes.c_float(eps), stream()), "norm_quant")


EPI_GELU_Q4, EPI_GEGLU_Q4 = 4, 5


def had64(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal block-diagonal Hadamard (Sylvester order, block 64) along the last dim (K % 64 == 0)."""
    shp = x.shape
    v = x.float().reshape(-1, 64)
    h = 1
    while h < 64:
        v = v.reshape(-1, 64 // (2 * h), 2, h)
        a, b = v[:, :, 0], v[:, :, 1]
        v = torch.stack([a + b, a - b], 2).reshape(-1, 64)
        h *= 2
    return (v / 8.0).reshape(shp)


def pack4(q: torch.Tensor) -> torch.Tensor:
    """int values in [-8, 7] [..., K] -> uint8 [..., K/2], element 2i in the low nibble."""
    q = q.to(torch.int32) & 0xF
    return (q[..., 0::2] | (q[..., 1::2] << 4)).to(torch.uint8).contiguous()


def unpack4(b: torch.Tensor) -> torch.Tensor:
    b = b.to(torch.int32)
    lo, hi = b & 0xF, (b >> 4) & 0xF
    lo = torch.where(lo > 7, lo - 16, lo)
    hi = torch.where(hi > 7, hi - 16, hi)
    return torch.stack([lo, hi], -1).reshape(*b.shape[:-1], b.shape[-1] * 2)


def had_full(x: torch.Tensor, block: int | None = None) -> torch.Tensor:
    """Orthonormal Sylvester Hadamard over the whole last dim (a power of two), or block-diagonal with `block`."""
    n = block or x.shape[-1]
    h = torch.ones(1, 1, device=x.device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (x.float().reshape(*x.shape[:-1], -1, n) @ (h / math.sqrt(n))).reshape(x.shape)


def quant_weight_int4(w: torch.Tensor, hadamard: bool | int | str = True, grid: int = 17):
    """w [N, K] -> (packed int4 [N, K/2], per-output-channel scale [N]): optional block Hadamard on K (True: 64-blocks,
    "full": whole K), symmetric [-8, 7], clipping ratio chosen per row to minimize squared error."""
    if hadamard == "full":
        w = had_full(w)
    elif isinstance(hadamard, int) and not isinstance(hadamard, bool):
        w = had_full(w, hadamard)
    else:
        w = had64(w) if hadamard else w.float()
    amax = w.abs().amax(1, keepdim=True).clamp_min(1e-12)
    best_e = torch.full_like(amax, float("inf"))
    best_s = amax / 7.0
    for r in torch.linspace(0.6, 1.0, grid).tolist():
        s = amax * r / 7.0
        e = ((torch.round(w / s).clamp(-8, 7) * s - w) ** 2).sum(1, keepdim=True)
        better = e < best_e
        best_e, best_s = torch.where(better, e, best_e), torch.where(better, s, best_s)
    q = torch.round(w / best_s).clamp(-8, 7)
    return pack4(q), best_s.squeeze(1).float().contiguous()


def quant_act_int4(x: torch.Tensor, mp: int | None = None, hadamard: bool = True):
    """x [M, K] -> (packed int4 [Mp, K/2], scales [K/64, Mp]); per-(row, 64) amax / 7 like the device producers."""
    m, k = x.shape
    mp = mp or m
    xh = (had64(x) if hadamard else x.float()).reshape(m, k // 64, 64)
    s = xh.abs().amax(-1) / 7.0
    q = torch.round(xh / torch.where(s > 0, s, torch.ones_like(s))[..., None]).clamp(-8, 7).reshape(m, k)
    qp = torch.zeros(mp, k // 2, dtype=torch.uint8, device=x.device)
    qp[:m] = pack4(q)
    sp = torch.zeros(k // 64, mp, device=x.device)
    sp[:, :m] = s.T
    return qp, sp.contiguous()


def dequant_act4(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    v = unpack4(q).float()
    mp, k = v.shape
    return (v.reshape(mp, k // 64, 64) * s.T[..., None]).reshape(mp, k)


def norm_quant4(mode, x, w, b, out, scale, m, eps=1e-6, hb=64):
    """x f32 [Mp, K] -> int4 out [Mp, Kp/2] (Kp >= K: zero-padded columns), scales [Kp/64, Mp]; hb=2048: full-row
    Hadamard (K = 2048) and one scale per row [Mp]."""
    mp = out.shape[0]
    k, kp = x.shape[1], out.shape[1] * 2
    check(lib("igemm").pf_norm_quant4(mode, ptr(x), ptr(w), ptr(b), ptr(out), ptr(scale), m, mp, k, kp,
                                      ctypes.c_float(eps), hb, stream()), "norm_quant4")
