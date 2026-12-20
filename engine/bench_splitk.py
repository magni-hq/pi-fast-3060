"""Split-K for the residual-add GEMMs (EPI_RESID): wave quantization on 28 SMs. Times each prefix RESID shape for
several split factors (CUDA events) and checks the result against splits=1.

    /workspace/openpi/.venv/bin/python -m engine.bench_splitk
"""
import torch

from engine.quant import EPI_RESID, igemm, quant_act_int4, quant_weight_int4, quant_weight_int8


def quant_act_int8(x, mp, group=128):
    m, k = x.shape
    xp = torch.zeros(mp, k, device=x.device)
    xp[:m] = x
    g = xp.reshape(mp, k // group, group)
    s = g.abs().amax(-1).clamp_min(1e-8) / 127
    q = torch.round(g / s[..., None]).clamp(-127, 127).to(torch.int8).reshape(mp, k)
    return q, s.T.contiguous()


def timeit(fn, it=50):
    for _ in range(5):
        fn()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(it):
        fn()
    e1.record()
    e1.synchronize()
    return e0.elapsed_time(e1) / it * 1e3


def main():
    torch.manual_seed(0)
    dev = "cuda"
    shapes = [("gemma down", 4, 525, 576, 2048, 16384), ("gemma o", 8, 525, 576, 2048, 2048),
              ("siglip fc2", 4, 512, 512, 1152, 4352), ("siglip o", 8, 512, 512, 1152, 1152),
              ("projector", 8, 512, 512, 2048, 1152)]
    for name, bits, m, mp, n, k in shapes:
        x = torch.randn(m, k, device=dev)
        w = torch.randn(n, k, device=dev) * 0.02
        if bits == 4:
            aq, as_ = quant_act_int4(x, mp)
            wq, ws = quant_weight_int4(w)
            g = 64
        else:
            aq, as_ = quant_act_int8(x, mp)
            wq, ws = quant_weight_int8(w)
            g = 128
        out = torch.zeros(mp, n, device=dev)
        igemm(aq, as_, wq, ws, out, EPI_RESID, group=g, bits=bits)
        ref = out.clone()
        line = f"{name:11s} M{mp} N{n} K{k}:"
        for sp in (1, 2, 3, 4, 6, 7, 8):
            if (k // (2 if bits == 4 else 1)) // 64 < sp * 2:
                continue
            out.zero_()
            igemm(aq, as_, wq, ws, out, EPI_RESID, group=g, bits=bits, splits=sp)
            err = ((out - ref).abs().max() / ref.abs().max()).item()
            us = timeit(lambda: igemm(aq, as_, wq, ws, out, EPI_RESID, group=g, bits=bits, splits=sp))
            line += f"  s{sp} {us:6.1f}us{'' if err < 1e-5 else f' ERR {err:.1e}'}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
