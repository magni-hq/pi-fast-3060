"""Per-stage latency of the openpi PyTorch pi0.5 path (eager, no torch.compile).

Stages: embed_prefix (SigLIP + token embeds), prefix LLM pass (KV-cache fill, = remainder),
denoise_step x N (action expert). Timed with CUDA events around wrapped methods.

    cd /workspace/openpi && .venv/bin/python /workspace/pi-fast-3060/bench/stage_breakdown.py \
        --ckpt /workspace/ckpt/pi05_libero_pytorch
"""
from __future__ import annotations

import argparse
import dataclasses
import statistics
from collections import defaultdict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pi05_libero")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--iters", type=int, default=50)
    a = ap.parse_args()

    import torch
    from openpi.policies import libero_policy, policy_config
    from openpi.training import config as _config

    cfg = _config.get_config(a.config)
    cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, pytorch_compile_mode=None))
    policy = policy_config.create_trained_policy(cfg, a.ckpt, pytorch_device="cuda:0")
    model = policy._model  # noqa: SLF001
    obs = libero_policy.make_libero_example()

    acc: dict[str, list[float]] = defaultdict(list)
    cur: dict[str, float] = defaultdict(float)

    def timed(name, fn):
        def wrapper(*args, **kw):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            out = fn(*args, **kw)
            e.record()
            e.synchronize()
            cur[name] += s.elapsed_time(e)
            return out
        return wrapper

    model.embed_prefix = timed("embed_prefix(vision+embed)", model.embed_prefix)
    model.denoise_step = timed("denoise_steps(action expert)", model.denoise_step)
    # Policy binds model.sample_actions at construction, so patch its reference.
    policy._sample_actions = timed("sample_actions(total)", policy._sample_actions)  # noqa: SLF001

    for i in range(10 + a.iters):
        cur.clear()
        policy.infer(obs)
        if i >= 10:
            for k, v in cur.items():
                acc[k].append(v)
            acc["prefix_llm(kv fill)+misc"].append(
                cur["sample_actions(total)"] - cur["embed_prefix(vision+embed)"] - cur["denoise_steps(action expert)"])

    tot = statistics.median(acc["sample_actions(total)"])
    for k, v in acc.items():
        m = statistics.median(v)
        print(f"{k:<34} {m:8.2f} ms  {100 * m / tot:5.1f}%")


if __name__ == "__main__":
    main()
