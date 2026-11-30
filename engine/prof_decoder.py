"""Per-phase decoder timeline from %globaltimer stamps (block 0): where does a step go?"""
import numpy as np
import torch

from engine.decoder import Decoder
from engine.test_decoder import CKPT, REF, prefix_kv
from engine.ref_decoder import DecoderWeights


def main():
    kv = prefix_kv([0])[0]
    w = DecoderWeights.from_safetensors(CKPT + "/model.safetensors").w
    dec = Decoder(w, keep_ref=False)
    dec.set_prefix([k.cuda().float() for k in kv["kp"]], [v.cuda().float() for v in kv["vp"]], kv["n_valid"])
    per_layer = 20
    per_step = 1 + per_layer * 18
    dec.prof = torch.zeros(10 * per_step + 5, dtype=torch.int64, device="cuda")
    noise = torch.from_numpy(np.load(REF)["noise_0"]).cuda()
    for _ in range(3):
        dec(noise)
    torch.cuda.synchronize()
    raw = dec.prof.cpu().numpy()
    w, n, ta, tm, te = raw[-5:]
    print(f"block 0 ring: {n} stages; per stage (thread 0, cycles): acquire {ta / n:.0f} (of which data wait {w / n:.0f}), "
          f"loads+mma {tm / n:.0f}, partial+epilogue {te / n:.0f}")
    t = raw[:-5].astype(np.float64) / 1e3  # us
    t = t - t[0]
    # per layer: qkv fill | gemm | epi | sync, attn | sync, o fill | gemm | epi | sync, gu ..., d ...
    names = ["qkv.fill", "qkv.gemm", "qkv.epi", "qkv.sync", "att", "att.sync", "comb", "comb.sync", "o.fill", "o.gemm", "o.epi", "o.sync",
             "gu.fill", "gu.gemm", "gu.epi", "gu.sync", "d.fill", "d.gemm", "d.epi", "d.sync"]
    ph = {n: [] for n in names}
    bound = []
    for s in range(10):
        base = s * per_step
        if s > 0:
            bound.append(t[base] - t[base - 1])
        prev = t[base]
        for l in range(18):
            for k, n in enumerate(names):
                i = base + 1 + l * per_layer + k
                ph[n].append(t[i] - prev)
                prev = t[i]
    print(f"total (stamps) {t[-1] / 1e3:.2f} ms")
    for n in names:
        print(f"  {n:9s} mean {np.mean(ph[n]):7.2f} us  x180 = {np.sum(ph[n]) / 1e3:6.2f} ms")
    print(f"  step boundary (final + init) mean {np.mean(bound):.2f} us")


if __name__ == "__main__":
    main()
