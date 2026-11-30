"""W8A8 prefix (SigLIP + projector + Gemma K/V) vs the fp32 spec's K/V (engine/test_decoder.py caches them), and
per-stage timing.

    cd /workspace/pi-fast-3060 && /workspace/openpi/.venv/bin/python -m engine.test_prefix [--frames 0 1]
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from engine.prefix import Prefix
from engine.test_decoder import CKPT, OBS, PROMPT, prefix_kv, tokenize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, nargs="*", default=[0, 1])
    a = ap.parse_args()
    kv = prefix_kv(a.frames)
    toks = tokenize(PROMPT)
    n = 512 + toks.numel()
    kc = torch.zeros(18, 1024, 256, dtype=torch.float16, device="cuda")
    vc = torch.zeros_like(kc)
    pre = Prefix(CKPT, n, kc, vc)
    pre.set_prompt(toks, toks.numel())
    print(f"prefix built: rows {n} (Mp {pre.mp}), torch allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
    d = np.load(OBS)
    with torch.no_grad():
        for i in a.frames:
            pre.imgs.copy_(torch.from_numpy(np.stack([d[f"img_{i}"], d[f"wrist_{i}"]])))
            pre()
            torch.cuda.synchronize()
            worst = (2.0, -1)
            for layer in range(18):
                rk, rv = kv[i]["kp"][layer].cuda(), kv[i]["vp"][layer].cuda()
                ck = F.cosine_similarity(kc[layer, :n].float().flatten(), rk.flatten(), dim=0).item()
                cv = F.cosine_similarity(vc[layer, :n].float().flatten(), rv.flatten(), dim=0).item()
                worst = min(worst, (min(ck, cv), layer))
                if layer in (0, 8, 17):
                    print(f"  frame {i} L{layer:02d}: K cos {ck:.6f}  V cos {cv:.6f}")
            print(f"  frame {i}: worst layer L{worst[1]:02d} cos {worst[0]:.6f}")
        # timing
        for name, fn in [("vision+proj", pre.vision), ("gemma", pre.gemma), ("prefix", pre)]:
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                fn()
            torch.cuda.current_stream().wait_stream(s)
            with torch.cuda.graph(g):
                fn()
            for _ in range(5):
                g.replay()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ts = []
            for _ in range(30):
                e0.record()
                g.replay()
                e1.record()
                e1.synchronize()
                ts.append(e0.elapsed_time(e1))
            print(f"{name:12s} graph replay median {np.median(ts):.3f} ms")


if __name__ == "__main__":
    main()
