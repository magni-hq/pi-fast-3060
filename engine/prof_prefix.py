"""Per-kernel CUDA time of the prefix (torch.profiler / CUPTI), grouped by kernel name."""
import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

from engine.prefix import Prefix
from engine.test_decoder import CKPT, OBS, PROMPT, tokenize


def main():
    toks = tokenize(PROMPT)
    n = 512 + toks.numel()
    kc = torch.zeros(18, 1024, 256, dtype=torch.float16, device="cuda")
    vc = torch.zeros_like(kc)
    pre = Prefix(CKPT, n, kc, vc)
    pre.set_prompt(toks, toks.numel())
    d = np.load(OBS)
    pre.imgs.copy_(torch.from_numpy(np.stack([d["img_0"], d["wrist_0"]])))
    for _ in range(3):
        pre()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            pre()
        torch.cuda.synchronize()
    rows = {}
    for e in prof.key_averages():
        if e.device_type.name == "CUDA" or getattr(e, "self_device_time_total", 0) > 0:
            t = getattr(e, "self_device_time_total", None) or e.self_cuda_time_total
            rows[e.key] = (t / 5 / 1e3, e.count // 5)
    tot = sum(v[0] for v in rows.values())
    print(f"total kernel time per prefix: {tot:.2f} ms")
    for k, (ms, c) in sorted(rows.items(), key=lambda kv: -kv[1][0])[:25]:
        print(f"  {ms:7.3f} ms  x{c:4d}  {k[:110]}")


if __name__ == "__main__":
    main()
