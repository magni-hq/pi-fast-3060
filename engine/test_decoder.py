"""Decoder megakernel vs the fp32 spec (original and int4-dequantized weights) and vs openpi JAX, on fixture frames.

    cd /workspace/pi-fast-3060 && /workspace/openpi/.venv/bin/python -m engine.test_decoder [--frames 0 1]
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from engine import ref_prefix as rp
from engine.decoder import Decoder, timesteps
from engine.ref_decoder import DecoderWeights, denoise_step

CKPT = "/workspace/ckpt/pi05_libero_pytorch"
OBS = "/workspace/FlashRT/examples/thor/assets/pi05_libero.npz"
REF = "/workspace/results/baselines/ref_jax.npz"
PROMPT = "pick up the black bowl and place it on the plate"


def tokenize(prompt: str) -> torch.Tensor:
    from openpi.models.tokenizer import PaligemmaTokenizer
    toks, mask = PaligemmaTokenizer(max_len=200).tokenize(prompt)
    return torch.from_numpy(np.asarray(toks)[np.asarray(mask)]).long()


def prefix_kv(frames: list[int]):
    """fp32 spec prefix K/V (exact RoPE table, JAX semantics) per frame, cached on disk."""
    out, todo = {}, []
    for i in frames:
        p = f"/workspace/results/kv_frame{i}.pt"
        if os.path.exists(p):
            out[i] = torch.load(p)
        else:
            todo.append(i)
    if todo:
        torch.set_float32_matmul_precision("highest")
        W = rp.PrefixWeights.from_safetensors(CKPT + "/model.safetensors")
        d = np.load(OBS)
        toks = tokenize(PROMPT).cuda()
        with torch.no_grad():
            for i in todo:
                views = [torch.from_numpy(d[f"img_{i}"]).cuda(), torch.from_numpy(d[f"wrist_{i}"]).cuda()]
                kp, vp, n_valid, _ = rp.prefix_kv(W, views, [True, True], toks, torch.ones_like(toks, dtype=torch.bool),
                                                  "exact")
                out[i] = {"kp": [k.cpu() for k in kp], "vp": [v.cpu() for v in vp], "n_valid": n_valid}
                torch.save(out[i], f"/workspace/results/kv_frame{i}.pt")
        del W
        torch.cuda.empty_cache()
    return out


def unnorm(x: torch.Tensor) -> np.ndarray:
    st = json.load(open(f"{CKPT}/assets/physical-intelligence/libero/norm_stats.json"))["norm_stats"]["actions"]
    q01, q99 = np.array(st["q01"]), np.array(st["q99"])
    a = x[:, :7].double().cpu().numpy()
    return (a + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01


def cos(a, b):
    a, b = np.ravel(a), np.ravel(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def spec(w, kp, vp, n_valid, noise, nsteps=10):
    W = DecoderWeights(w)
    x = noise.clone()
    dt = -1.0 / nsteps
    for t in timesteps(nsteps):
        x = x + dt * denoise_step(W, kp, vp, n_valid, x, t.cuda())
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, nargs="*", default=[0, 1])
    a = ap.parse_args()
    kv = prefix_kv(a.frames)
    ref = np.load(REF)
    torch.set_float32_matmul_precision("highest")
    w = DecoderWeights.from_safetensors(CKPT + "/model.safetensors").w
    t0 = time.time()
    dec = Decoder(w)
    print(f"decoder built in {time.time() - t0:.1f}s: stream {dec.stream_bytes / 1e6:.1f} MB/step, blocks {dec.nb}, "
          f"stages/step per block {dec.stages_step.min().item()}..{dec.stages_step.max().item()}")
    with torch.no_grad():
        for i in a.frames:
            kp = [k.cuda().float() for k in kv[i]["kp"]]
            vp = [v.cuda().float() for v in kv[i]["vp"]]
            n_valid = kv[i]["n_valid"]
            noise = torch.from_numpy(ref[f"noise_{i}"]).cuda().float()
            x_fp = spec(w, kp, vp, n_valid, noise)
            x_q = spec(dec.wq, kp, vp, n_valid, noise)
            dec.set_prefix(kp, vp, n_valid)
            x_k = dec(noise)
            jax = ref[f"actions_{i}"]
            print(f"frame {i}: n_valid {n_valid}")
            print(f"  spec fp32      vs JAX  actions cos {cos(unnorm(x_fp), jax):.6f}")
            print(f"  spec int4-deq  vs JAX  actions cos {cos(unnorm(x_q), jax):.6f}")
            print(f"  kernel         vs JAX  actions cos {cos(unnorm(x_k), jax):.6f}")
            print(f"  kernel vs spec int4-deq: x cos {F.cosine_similarity(x_k.flatten(), x_q.flatten(), dim=0).item():.6f}"
                  f" max|err| {(x_k - x_q).abs().max().item():.4f}")
        # timing (graph replay of the decoder alone)
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            dec.launch()
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            dec.launch()
        for _ in range(20):
            g.replay()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ts = []
        for _ in range(50):
            e0.record()
            g.replay()
            e1.record()
            e1.synchronize()
            ts.append(e0.elapsed_time(e1))
        ms = float(np.median(ts))
        print(f"decoder graph replay: median {ms:.3f} ms (min {min(ts):.3f}); weight stream "
              f"{dec.stream_bytes * dec.nsteps / ms / 1e6:.1f} GB/s effective")


if __name__ == "__main__":
    main()
