"""Compare two action dumps frame by frame: cosine similarity and max abs error.

    python compare_actions.py ref.npz candidate.npz [--key-a actions_{i}] [--key-b actions_{i}]
"""
import argparse

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("cand")
    ap.add_argument("--key-a", default="actions_{i}")
    ap.add_argument("--key-b", default="actions_{i}")
    a = ap.parse_args()
    r, c = np.load(a.ref), np.load(a.cand)
    cos, mae = [], []
    for i in range(int(r["n"])):
        x = r[a.key_a.format(i=i)].astype(np.float64).ravel()
        y = c[a.key_b.format(i=i)].astype(np.float64)
        y = y.reshape(-1)[: x.size] if y.size >= x.size else y.ravel()
        cos.append(float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12)))
        mae.append(float(np.abs(x - y).max()))
    print(f"frames {len(cos)}  cosine mean {np.mean(cos):.6f} min {np.min(cos):.6f}  max|err| {np.max(mae):.5f}")


if __name__ == "__main__":
    main()
