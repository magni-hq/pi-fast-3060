"""Compare two action dumps frame by frame: cosine similarity and max abs error.

    python compare_actions.py ref.npz candidate.npz [--key-a actions_{i}] [--key-b actions_{i}]
"""
import argparse

import numpy as np


def compare(r, c, key_a="actions_{i}", key_b="actions_{i}"):
    n, draws = int(r["n"]), int(r.get("draws", 1))
    if n <= 0 or draws <= 0 or n != int(c["n"]) or draws != int(c.get("draws", 1)):
        raise ValueError("frame or draw count mismatch")
    for k in ("prompt", "seed"):
        if k in r or k in c:
            if k not in r or k not in c or not np.array_equal(r[k], c[k]):
                raise ValueError("unmatched " + k)
    cos, mae = [], []
    for frame in range(n):
        for draw in range(draws):
            index = str(frame) if not draw else f"{frame}_{draw}"
            noise = "noise_" + index
            if noise in r or noise in c:
                if noise not in r or noise not in c or not np.array_equal(r[noise], c[noise]):
                    raise ValueError("noise mismatch")
            x, y = (np.asarray(d[key.format(i=index)], dtype=np.float64)
                    for d, key in ((r, key_a), (c, key_b)))
            if x.shape != y.shape or not x.size or not np.isfinite([x, y]).all():
                raise ValueError("invalid action shape or value")
            norm = np.linalg.norm(x) * np.linalg.norm(y)
            if not np.isfinite(norm) or norm == 0:
                raise ValueError("undefined action cosine")
            cos.append(float(np.vdot(x, y) / norm))
            mae.append(float(np.abs(x - y).max()))
    return cos, mae


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("cand")
    ap.add_argument("--key-a", default="actions_{i}")
    ap.add_argument("--key-b", default="actions_{i}")
    a = ap.parse_args()
    r, c = np.load(a.ref), np.load(a.cand)
    cos, mae = compare(r, c, a.key_a, a.key_b)
    print(f"samples {len(cos)}  cosine mean {np.mean(cos):.6f} min {np.min(cos):.6f}  max|err| {np.max(mae):.5f}")


if __name__ == "__main__":
    main()
