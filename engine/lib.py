"""ctypes loaders for the CUDA kernels in engine/build/."""
from __future__ import annotations

import ctypes
import os

import torch

_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build")
_libs: dict[str, ctypes.CDLL] = {}


def lib(name: str) -> ctypes.CDLL:
    if name not in _libs:
        _libs[name] = ctypes.CDLL(os.path.join(_DIR, f"lib{name}.so"))
    return _libs[name]


def ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
    return ctypes.c_void_p(0 if t is None else t.data_ptr())


def stream() -> ctypes.c_void_p:
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


def check(rc: int, what: str = "") -> None:
    if rc != 0:
        raise RuntimeError(f"kernel launch failed ({what}): rc={rc}")
