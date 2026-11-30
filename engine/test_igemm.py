"""igemm kernel vs a torch reference on the same quantized operands (exact up to fp32 summation order)."""
import time

import torch
import torch.nn.functional as F

from engine.quant import (EPI_F16, EPI_GEGLU_Q8, EPI_GELU_Q8, EPI_RESID, dequant_act, igemm, norm_quant,
                          quant_act_int8, quant_weight_int8)


def bench(fn, it=50):
    fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(it):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / it * 1e6


def main():
    torch.manual_seed(0)
    dev = "cuda"
    for (m, n, k, group) in [(525, 2560, 2048, 128), (512, 1152, 4352, 128), (512, 3456, 1152, 128), (525, 2048, 16384, 64), (525, 32768, 2048, 128)]:
        mp = (m + 191) // 192 * 192 if m % 128 else m
        x = torch.randn(m, k, device=dev) * (1 + 3 * (torch.rand(k, device=dev) > 0.98))
        w = torch.randn(n, k, device=dev) * 0.02
        aq, as_ = quant_act_int8(x, group, mp)
        wq, ws = quant_weight_int8(w)
        bias = torch.randn(n, device=dev)
        ref = dequant_act(aq, as_, group) @ (wq.float() * ws[:, None]).T + bias
        out = torch.empty(mp, n, dtype=torch.float16, device=dev)
        igemm(aq, as_, wq, ws, out, EPI_F16, bias=bias, group=group)
        err = ((out[:m].float() - ref[:m]).abs().max() / ref[:m].abs().max()).item()
        cos = F.cosine_similarity(out[:m].float().flatten(), ref[:m].flatten(), dim=0).item()
        us = bench(lambda: igemm(aq, as_, wq, ws, out, EPI_F16, bias=bias, group=group))
        print(f"f16   M{m} N{n} K{k} g{group}: rel max err {err:.2e} cos {cos:.7f}  {us:7.1f} us  "
              f"{2 * mp * n * k / us / 1e6:6.1f} TOPS (padded)")
        xr = torch.randn(mp, n, device=dev)
        x0 = xr.clone()
        igemm(aq, as_, wq, ws, xr, EPI_RESID, bias=bias, group=group)
        print(f"resid max err {((xr - x0)[:m] - ref[:m]).abs().max().item():.2e}")
    # quantizing epilogues
    k = 1152
    for m, mp, epi, n in [(512, 512, EPI_GELU_Q8, 4352), (512, 512, EPI_GEGLU_Q8, 4096),
                          (525, 576, EPI_GELU_Q8, 4352), (525, 576, EPI_GEGLU_Q8, 4096)]:
        x = torch.randn(m, k, device=dev)
        w = torch.randn(n, k, device=dev) * 0.05
        bias = torch.randn(n, device=dev) * 0.1
        aq, as_ = quant_act_int8(x, 128, mp)
        wq, ws = quant_weight_int8(w)
        y = dequant_act(aq, as_, 128) @ (wq.float() * ws[:, None]).T + bias
        if epi == EPI_GELU_Q8:
            ref, og = F.gelu(y, approximate="tanh"), 128
        else:  # n8 tiles alternate gate / up
            yt = y.reshape(mp, n // 16, 2, 8)
            ref, og = (F.gelu(yt[:, :, 0], approximate="tanh") * yt[:, :, 1]).reshape(mp, n // 2), 64
        on = ref.shape[1]
        oq = torch.empty(mp, on, dtype=torch.int8, device=dev)
        osc = torch.empty(on // og, mp, device=dev)
        igemm(aq, as_, wq, ws, oq, epi, bias=bias, out_scale=osc, group=128)
        got = dequant_act(oq, osc, og)
        cos = F.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
        print(f"epi {epi}: cos vs fp32 {cos:.6f} max err {(got - ref).abs().max().item():.3e} "
              f"(int8 step {ref.abs().max().item() / 127:.3e})")
    # norm + quant
    m, mp, k = 525, 640, 2048
    x = torch.randn(m, k, device=dev) * 3
    w = torch.randn(k, device=dev) * 0.3
    b = torch.randn(k, device=dev) * 0.1
    for mode in (0, 1):
        xp = torch.zeros(mp, k, device=dev)
        xp[:m] = x
        ref = F.layer_norm(x, (k,), w, b, 1e-6) if mode == 0 else x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + w)
        q = torch.empty(mp, k, dtype=torch.int8, device=dev)
        s = torch.empty(k // 128, mp, device=dev)
        norm_quant(mode, xp, w, b, q, s, m)
        got = dequant_act(q, s, 128)[:m]
        print(f"norm mode {mode}: cos {F.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item():.6f} "
              f"pad rows zero {bool((q[m:] == 0).all())}")


if __name__ == "__main__":
    main()
