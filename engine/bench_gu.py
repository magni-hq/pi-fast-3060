"""Gemma gate/up W4A4 GEMM alone (EPI_GEGLU_Q4, M 525 of Mp 576, N 32768, K 2048): timing / ncu target.

    /workspace/openpi/.venv/bin/python -m engine.bench_gu [--epi 5] [--n 32768] [--k 2048] [--it 50]
"""
import argparse

import torch

from engine.quant import EPI_GEGLU_Q4, igemm, quant_act_int4, quant_weight_int4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epi", type=int, default=EPI_GEGLU_Q4)
    ap.add_argument("--n", type=int, default=32768)
    ap.add_argument("--k", type=int, default=2048)
    ap.add_argument("--m", type=int, default=525)
    ap.add_argument("--it", type=int, default=50)
    ap.add_argument("--group", type=int, default=64)
    a = ap.parse_args()
    torch.manual_seed(0)
    mp = a.m if a.m % 128 == 0 and a.m % 192 else (a.m + 191) // 192 * 192  # as engine/prefix.py
    x = torch.randn(a.m, a.k, device="cuda")
    w = torch.randn(a.n, a.k, device="cuda") * 0.02
    aq, as_ = quant_act_int4(x, mp)
    if a.group == 128:
        as_ = as_[::2].contiguous()
    if a.group == 0:  # per-row scales (full-row Hadamard producer)
        as_ = as_[0].contiguous()
    wq, ws = quant_weight_int4(w, hadamard="full" if a.group == 0 else True)
    if a.epi in (4, 5):
        nout = a.n // (2 if a.epi == 5 else 1)
        out = torch.zeros(mp, nout // 2, dtype=torch.uint8, device="cuda")
        osc = torch.zeros(nout // 64, mp, device="cuda")
    else:
        out = torch.zeros(mp, a.n, dtype=torch.float32 if a.epi == 1 else torch.float16, device="cuda")
        osc = None
    fn = lambda: igemm(aq, as_, wq, ws, out, a.epi, out_scale=osc, group=a.group, bits=4, m_valid=a.m)  # noqa: E731
    for _ in range(3):
        fn()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(a.it):
        fn()
    e1.record()
    e1.synchronize()
    us = e0.elapsed_time(e1) / a.it * 1e3
    print(f"epi {a.epi} M{a.m}/{mp} N{a.n} K{a.k}: {us:.1f} us, {2 * mp * a.n * a.k / us / 1e6:.1f} TOPS (padded rows)")


if __name__ == "__main__":
    main()
