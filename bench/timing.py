"""Latency measurement protocol shared by every engine we benchmark.

Matches FlashRT's published protocol (200 warmup calls, 1000 timed calls, median)
and additionally reports tail latency. Two scopes are always measured separately:

* ``gpu``  - CUDA-event time around the device work only (what FlashRT's tables report).
* ``e2e``  - host wall clock from host-resident observation to host-resident actions.
"""
from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass
from typing import Callable


@dataclass
class LatencyStats:
    name: str
    scope: str
    n: int
    p50_ms: float
    p90_ms: float
    p99_ms: float
    mean_ms: float
    min_ms: float
    max_ms: float

    def line(self) -> str:
        return (f"{self.name:<40} {self.scope:<4} p50 {self.p50_ms:8.3f}  p90 {self.p90_ms:8.3f}  "
                f"p99 {self.p99_ms:8.3f}  min {self.min_ms:8.3f}  ms  (n={self.n})")


def _pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    k = min(len(s) - 1, max(0, round(q * (len(s) - 1))))
    return s[k]


def summarize(name: str, scope: str, ms: list[float]) -> LatencyStats:
    return LatencyStats(name, scope, len(ms), statistics.median(ms), _pct(ms, 0.90), _pct(ms, 0.99),
                        statistics.fmean(ms), min(ms), max(ms))


def measure(name: str, fn: Callable[[], object], *, warmup: int = 200, iters: int = 1000,
            sync: Callable[[], None] | None = None,
            gpu_timer: Callable[[Callable[[], object]], float] | None = None) -> list[LatencyStats]:
    """Time ``fn``. ``sync`` must block until device work is done (e.g. torch.cuda.synchronize).

    ``gpu_timer(fn) -> ms`` optionally times device-only work with CUDA events.
    """
    sync = sync or (lambda: None)
    for _ in range(warmup):
        fn()
    sync()
    e2e: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        sync()
        e2e.append((time.perf_counter() - t0) * 1e3)
    out = [summarize(name, "e2e", e2e)]
    if gpu_timer is not None:
        out.append(summarize(name, "gpu", [gpu_timer(fn) for _ in range(iters)]))
    return out


def torch_gpu_timer(fn: Callable[[], object]) -> float:
    import torch

    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


def dump(stats: list[LatencyStats], path: str, meta: dict | None = None) -> None:
    with open(path, "w") as f:
        json.dump({"meta": meta or {}, "stats": [asdict(s) for s in stats]}, f, indent=2)
