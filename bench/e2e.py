"""pi-fast-3060 end-to-end benchmark, FlashRT protocol (200 warmup, 1000 timed, median): host numpy observation ->
host numpy actions, cycling the 8 fixture frames; fixed-noise accuracy vs the openpi JAX reference; peak VRAM.

    cd /workspace/pi-fast-3060 && /workspace/openpi/.venv/bin/python -m bench.e2e --out res.json
"""
import argparse
import itertools
import subprocess
import threading
import time

import numpy as np
import torch

from bench.timing import dump, measure
from engine.engine import PiFast3060

CKPT = "/workspace/ckpt/pi05_libero_pytorch"
OBS = "/workspace/FlashRT/examples/thor/assets/pi05_libero.npz"
PROMPT = "pick up the black bowl and place it on the plate"


class VramPeak:
    """Device-wide used memory (nvidia-smi), sampled every 50 ms: includes the CUDA context, unlike torch's counter."""

    def __init__(self):
        self.peak, self._stop = 0, False
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while not self._stop:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout
            self.peak = max(self.peak, int(out.split()[0]))
            time.sleep(0.05)

    def stop(self):
        self._stop = True
        self.t.join()
        return self.peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="/workspace/results/baselines/ref_jax.npz")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--steps", type=int, default=10, help="denoise steps (10 = openpi; fewer is a different mode)")
    a = ap.parse_args()
    vram = VramPeak()
    d = np.load(OBS)
    frames = [(d[f"img_{i}"], d[f"wrist_{i}"]) for i in range(int(d["n"]))]
    t0 = time.time()
    eng = PiFast3060(CKPT, PROMPT, max_tokens=a.max_tokens, nsteps=a.steps)
    print(f"engine built in {time.time() - t0:.1f} s")
    ref = np.load(a.ref)
    coss, errs = [], []
    draws = int(ref["draws"]) if "draws" in ref else 1
    for i, (b, w) in enumerate(frames):
        for rr in range(draws):
            sfx = f"{i}" if rr == 0 else f"{i}_{rr}"
            eng.set_noise(ref[f"noise_{sfx}"])
            act = eng.infer(b, w).astype(np.float64).ravel()
            r = ref[f"actions_{sfx}"].astype(np.float64).ravel()
            coss.append(float(act @ r / (np.linalg.norm(act) * np.linalg.norm(r))))
            errs.append(float(np.abs(act - r).max()))
    print(f"[{a.steps} steps] accuracy vs openpi JAX 10 steps ({len(coss)} samples = 8 frames x {draws} noise draws): "
          f"cos median {np.median(coss):.6f} p25 {np.percentile(coss, 25):.6f} p10 {np.percentile(coss, 10):.6f} "
          f"mean {np.mean(coss):.6f} min {np.min(coss):.6f} (< 0.99: {sum(c < 0.99 for c in coss)}) max|err| {np.max(errs):.4f}")
    eng.set_noise(None)
    cyc = itertools.cycle(frames)
    stats = measure("pi-fast-3060", lambda: eng.infer(*next(cyc)), warmup=a.warmup, iters=a.iters,
                    sync=torch.cuda.synchronize)
    peak = vram.stop()
    for s in stats:
        print(s.line())
    # GPU-only: CUDA-event time of the frame graph replay (no host copies)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    gpu = []
    for _ in range(200):
        e0.record()
        eng.graph.replay()
        e1.record()
        e1.synchronize()
        gpu.append(e0.elapsed_time(e1))
    gpu_p50 = float(np.median(gpu))
    print(f"graph replay (GPU only): p50 {gpu_p50:.3f} ms")
    print(f"peak VRAM (device-wide, nvidia-smi): {peak} MiB; torch max allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    if a.out:
        dump(stats, a.out, {"denoise_steps": a.steps, "accuracy_cos_mean": float(np.mean(coss)), "accuracy_cos_min": float(np.min(coss)),
                            "accuracy_cos": coss, "peak_vram_mib": peak, "gpu_graph_p50_ms": gpu_p50,
                            "torch_max_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                            "boundary": "host uint8 images -> pinned H2D -> CUDA graph (prefix, decoder, unnormalize)"
                                        " -> D2H numpy actions"})


if __name__ == "__main__":
    main()
