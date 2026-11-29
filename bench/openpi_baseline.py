"""Baseline: official openpi policy latency (JAX or converted PyTorch checkpoint).

Run inside the openpi venv:
    uv run python /workspace/pi-fast-3060/bench/openpi_baseline.py --config pi05_libero --ckpt <dir> [--iters 300]
``policy.infer`` returns host numpy arrays, so the measured time is end-to-end
(host observation -> host actions), including openpi's input/output transforms.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from timing import dump, measure  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pi05_libero")
    ap.add_argument("--ckpt", required=True, help="local dir or gs:// path")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--device", default=None, help="pytorch device, e.g. cuda:0 (PyTorch checkpoints only)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from openpi.policies import libero_policy, policy_config
    from openpi.shared import download
    from openpi.training import config as _config

    cfg = _config.get_config(a.config)
    ckpt = download.maybe_download(a.ckpt)
    kw = {"pytorch_device": a.device} if a.device else {}
    policy = policy_config.create_trained_policy(cfg, ckpt, **kw)
    obs = libero_policy.make_libero_example()
    backend = "pytorch" if os.path.exists(os.path.join(ckpt, "model.safetensors")) else "jax"

    stats = measure(f"openpi-{backend}:{a.config}", lambda: policy.infer(obs), warmup=a.warmup, iters=a.iters)
    for s in stats:
        print(s.line())
    if a.out:
        dump(stats, a.out, {"config": a.config, "ckpt": str(ckpt), "backend": backend})


if __name__ == "__main__":
    main()
