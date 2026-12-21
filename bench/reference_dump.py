"""Ground-truth actions from openpi for the fixture frames, with fixed per-frame noise.

Every engine is checked against these: same observations, same noise, compare the final (unnormalized) actions.
Backend follows the checkpoint (JAX params dir or PyTorch model.safetensors).

    cd /workspace/openpi && .venv/bin/python /workspace/pi-fast-3060/bench/reference_dump.py \
        --ckpt /workspace/ckpt/pi05_libero --obs /workspace/FlashRT/examples/thor/assets/pi05_libero.npz \
        --out /workspace/results/ref_jax.npz
"""
from __future__ import annotations

import argparse
import dataclasses
import os

import numpy as np

PROMPT = "pick up the black bowl and place it on the plate"  # FlashRT bench default


def frame_noise(seed: int, i: int, horizon: int, dim: int) -> np.ndarray:
    return np.random.default_rng(seed + i).standard_normal((horizon, dim)).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pi05_libero")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--obs", required=True)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--eager", action="store_true", help="PyTorch: disable torch.compile")
    ap.add_argument("--out", required=True)
    ap.add_argument("--draws", type=int, default=1, help="noise draws per frame (draw r > 0: keys noise_i_r)")
    a = ap.parse_args()

    from openpi.policies import policy_config
    from openpi.training import config as _config

    cfg = _config.get_config(a.config)
    if a.eager:
        cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, pytorch_compile_mode=None))
    torch_ckpt = os.path.exists(os.path.join(a.ckpt, "model.safetensors"))
    policy = policy_config.create_trained_policy(cfg, a.ckpt, pytorch_device="cuda:0" if torch_ckpt else None)
    horizon, dim = cfg.model.action_horizon, cfg.model.action_dim

    d = np.load(a.obs)
    out = {"prompt": np.array(a.prompt), "seed": np.array(a.seed), "backend": np.array("torch" if torch_ckpt else "jax")}
    for i in range(int(d["n"])):
        obs = {"observation/image": d[f"img_{i}"], "observation/wrist_image": d[f"wrist_{i}"],
               "observation/state": d[f"state_{i}"], "prompt": a.prompt}
        for r in range(a.draws):
            noise = frame_noise(a.seed + 1000 * r, i, horizon, dim)
            sfx = f"{i}" if r == 0 else f"{i}_{r}"
            out[f"noise_{sfx}"] = noise
            out[f"actions_{sfx}"] = np.asarray(policy.infer(obs, noise=noise)["actions"], dtype=np.float32)
    out["draws"] = np.array(a.draws)
    np.savez(a.out, n=d["n"], **out)
    print("wrote", a.out, "actions shape", out["actions_0"].shape)


if __name__ == "__main__":
    main()
