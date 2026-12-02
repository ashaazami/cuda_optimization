"""One API, two backends: the same kernels written in CUDA (NVIDIA) and Metal (Apple).

    from cudalab.kernels_api import get_kernels
    K, backend = get_kernels()       # picks CUDA if available, else Metal
    K.matmul_tiled(A, B)
"""
from __future__ import annotations

from types import SimpleNamespace

import torch

FUNCS = {
    "vector_add": ["vector_add", "vector_add_grid_stride"],
    "matmul": ["matmul_uncoalesced", "matmul_naive", "matmul_tiled"],
    "reduction": ["sum_atomic", "sum_shared", "sum_warp"],
    "softmax": ["softmax"],
}


def _cuda_kernels() -> SimpleNamespace:
    from cudalab.ext import load_kernel

    ns = SimpleNamespace()
    for module, names in FUNCS.items():
        mod = load_kernel(module)
        for n in names:
            setattr(ns, n, getattr(mod, n))
    ns.sum_simd = ns.sum_warp  # alias so lesson code is identical on both backends
    return ns


def _metal_kernels() -> SimpleNamespace:
    from cudalab import metal

    ns = SimpleNamespace(**{n: getattr(metal, n) for names in FUNCS.values() for n in names if hasattr(metal, n)})
    ns.sum_warp = ns.sum_simd = metal.sum_simd
    return ns


def get_kernels(backend: str | None = None):
    if backend is None:
        backend = "cuda" if torch.cuda.is_available() else "metal" if torch.backends.mps.is_available() else None
    if backend == "cuda":
        return _cuda_kernels(), "cuda"
    if backend == "metal":
        return _metal_kernels(), "metal"
    raise RuntimeError("Custom kernels need an NVIDIA GPU (CUDA) or an Apple GPU (Metal).")
