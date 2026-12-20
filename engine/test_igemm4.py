"""int4 path: W4A4 GEMM (Hadamard-64, per-(row, 64) activation scales, per-channel weights), the int4 norm producer
and the gelu / geglu int4 epilogues, vs torch on the same quantized operands."""
import time

import torch
import torch.nn.functional as F

from engine.quant import (EPI_F16, EPI_GEGLU_Q4, EPI_GELU_Q4, EPI_RESID, dequant_act4, had64, had_full, igemm,
                          norm_quant4, pack4, quant_act_int4, quant_weight_int4, unpack4)


def bench(fn, it=30):
    fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(it):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / it * 1e6


def wdeq(wq, ws):
    return unpack4(wq).float() * ws[:, None]


def main():
    torch.manual_seed(0)
    dev = "cuda"
    for (m, mp, n, k) in [(525, 576, 32768, 2048), (525, 576, 2048, 16384), (512, 512, 4352, 1280), (512, 512, 1152, 4352)]:
        x = torch.randn(m, k, device=dev)
        w = torch.randn(n, k, device=dev) * 0.02
        aq, as_ = quant_act_int4(x, mp)
        wq, ws = quant_weight_int4(w)
        ref = dequant_act4(aq, as_) @ wdeq(wq, ws).T
        out = torch.empty(mp, n, dtype=torch.float16, device=dev)
        igemm(aq, as_, wq, ws, out, EPI_F16, group=64, bits=4)
        cos = F.cosine_similarity(out[:m].float().flatten(), ref[:m].flatten(), dim=0).item()
        err = ((out[:m].float() - ref[:m]).abs().max() / ref[:m].abs().max()).item()
        us = bench(lambda: igemm(aq, as_, wq, ws, out, EPI_F16, group=64, bits=4))
        print(f"w4a4 M{m}(Mp{mp}) N{n} K{k}: cos {cos:.7f} rel err {err:.1e}  {us:7.1f} us  "
              f"{2 * mp * n * k / us / 1e6:6.1f} TOPS (padded)")
        # end-to-end quantization error vs fp32 (for information)
        full = x @ w.T
        print(f"    vs fp32 x@w: cos {F.cosine_similarity(out[:m].float().flatten(), full.flatten(), dim=0).item():.5f}")
    # producers
    for mode in (0, 1):
        m, mp, k = 525, 576, 2048
        x = torch.randn(m, k, device=dev) * 2
        w = torch.randn(k, device=dev) * 0.3
        b = torch.randn(k, device=dev) * 0.1
        xp = torch.zeros(mp, k, device=dev)
        xp[:m] = x
        ref = F.layer_norm(x, (k,), w, b, 1e-6) if mode == 0 else x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + w)
        q = torch.empty(mp, k // 2, dtype=torch.uint8, device=dev)
        s = torch.empty(k // 64, mp, device=dev)
        norm_quant4(mode, xp, w, b, q, s, m)
        rq, rs = quant_act_int4(ref, mp)
        got = dequant_act4(q, s)[:m]
        print(f"norm_quant4 mode {mode}: cos vs had64(ref) {F.cosine_similarity(got.flatten(), had64(ref).flatten(), dim=0).item():.6f}"
              f"  codes equal to torch quantizer {(q[:m] == rq[:m]).float().mean().item():.4f}  pad zero {bool((q[m:] == 0).all())}")
    for epi, n, mp in [(EPI_GELU_Q4, 4352, 512), (EPI_GEGLU_Q4, 4096, 576)]:
        m, k = 512 if mp == 512 else 525, 1280
        x = torch.randn(m, k, device=dev)
        w = torch.randn(n, k, device=dev) * 0.05
        bias = torch.randn(n, device=dev) * 0.1
        aq, as_ = quant_act_int4(x, mp)
        wq, ws = quant_weight_int4(w)
        y = dequant_act4(aq, as_) @ wdeq(wq, ws).T + bias
        if epi == EPI_GELU_Q4:
            ref = F.gelu(y, approximate="tanh")
        else:
            yt = y.reshape(mp, n // 16, 2, 8)
            ref = (F.gelu(yt[:, :, 0], approximate="tanh") * yt[:, :, 1]).reshape(mp, n // 2)
        on = ref.shape[1]
        oq = torch.zeros(mp, on // 2, dtype=torch.uint8, device=dev)
        osc = torch.zeros(on // 64, mp, device=dev)
        igemm(aq, as_, wq, ws, oq, epi, bias=bias, out_scale=osc, group=64, bits=4)
        got = dequant_act4(oq, osc)[:m]
        cos = F.cosine_similarity(got.flatten(), had64(ref[:m]).flatten(), dim=0).item()
        print(f"epi {epi}: cos vs had64(fp32 ref) {cos:.6f}")
    # per-row activation scale path (Gemma gate/up): RMSNorm -> full-row Hadamard-2048 -> int4 with one scale per row,
    # GEMM with s32 accumulation over K (group=0), weights rotated by the same Hadamard
    m, mp, k, n = 525, 576, 2048, 4096
    x = torch.randn(m, k, device=dev) * 2
    x[:, 7] *= 30  # an outlier channel (the reason for the rotation)
    wn = torch.randn(k, device=dev) * 0.3
    xp = torch.zeros(mp, k, device=dev)
    xp[:m] = x
    ref = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + wn)
    rh = had_full(ref)
    q = torch.empty(mp, k // 2, dtype=torch.uint8, device=dev)
    s = torch.empty(mp, device=dev)
    norm_quant4(1, xp, wn, None, q, s, m, hb=2048)
    rs = rh.abs().amax(-1) / 7.0
    rq = pack4(torch.round(rh / rs[:, None]).clamp(-8, 7))
    got = unpack4(q[:m]).float() * s[:m, None]
    print(f"norm_quant4 hb=2048: cos vs had_full(ref) {F.cosine_similarity(got.flatten(), rh.flatten(), dim=0).item():.6f}"
          f"  codes equal {(q[:m] == rq).float().mean().item():.4f}  scale rel err {((s[:m] - rs).abs() / rs).max().item():.1e}"
          f"  pad zero {bool((q[m:] == 0).all() and (s[m:] == 0).all())}")
    # SigLIP fc1 producer: LayerNorm -> Hadamard-128 blocks over K = 1152 (padded to 1280) -> one scale per row
    m1, k1, kp1 = 512, 1152, 1280
    x1 = torch.randn(m1, k1, device=dev) * 2
    w1 = torch.randn(k1, device=dev) * 0.3
    b1 = torch.randn(k1, device=dev) * 0.1
    r1 = F.pad(had_full(F.layer_norm(x1, (k1,), w1, b1, 1e-6), 128), (0, kp1 - k1))
    q1 = torch.empty(m1, kp1 // 2, dtype=torch.uint8, device=dev)
    s1 = torch.empty(m1, device=dev)
    norm_quant4(0, x1, w1, b1, q1, s1, m1, hb=128)
    rs1 = r1.abs().amax(-1) / 7.0
    rq1 = pack4(torch.round(r1 / rs1[:, None]).clamp(-8, 7))
    print(f"norm_quant4 hb=128: codes equal {(q1 == rq1).float().mean().item():.4f}  scale rel err "
          f"{((s1 - rs1).abs() / rs1).max().item():.1e}")
    w = torch.randn(n, k, device=dev) * 0.02
    wq, ws = quant_weight_int4(w, hadamard="full")
    out = torch.zeros(mp, n, dtype=torch.float16, device=dev)
    igemm(q, s, wq, ws, out, EPI_F16, group=0, bits=4, m_valid=m)
    y = got @ wdeq(wq, ws).T
    print(f"w4a4 per-row: cos vs torch on the same operands {F.cosine_similarity(out[:m].float().flatten(), y.flatten(), dim=0).item():.7f}"
          f"  vs fp32 {F.cosine_similarity(out[:m].float().flatten(), (ref @ w.T).flatten(), dim=0).item():.5f}"
          f"  (g64 path vs fp32: {F.cosine_similarity(dequant_act4(*quant_act_int4(ref, mp))[:m] @ wdeq(*quant_weight_int4(w)).T, ref @ w.T, dim=-1).mean().item():.5f} row-mean)")


if __name__ == "__main__":
    main()
