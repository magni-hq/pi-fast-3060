"""Per-kernel CUDA time of one whole frame (the engine's graph body run eagerly under torch.profiler), and the
gap to the graph replay time.

    /workspace/openpi/.venv/bin/python -m bench.prof_frame
"""
import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

from bench.e2e import CKPT, OBS, PROMPT
from engine.engine import PiFast3060


def main():
    d = np.load(OBS)
    eng = PiFast3060(CKPT, PROMPT)
    eng.infer(d["img_0"], d["wrist_0"])
    with torch.no_grad():
        for _ in range(3):
            eng._body()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(5):
                eng._body()
            torch.cuda.synchronize()
    rows = {}
    for e in prof.key_averages():
        t = getattr(e, "self_device_time_total", 0) or 0
        if t > 0:
            rows[e.key] = (t / 5 / 1e3, e.count // 5)
    print(f"kernel time per frame: {sum(v[0] for v in rows.values()):.2f} ms")
    for k, (ms, c) in sorted(rows.items(), key=lambda kv: -kv[1][0])[:30]:
        print(f"  {ms:7.3f} ms  x{c:4d}  {k[:100]}")
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(50):
        e0.record()
        eng.graph.replay()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1))
    print(f"graph replay p50 {np.median(ts):.3f} ms")


if __name__ == "__main__":
    main()
