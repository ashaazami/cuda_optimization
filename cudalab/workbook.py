"""Helpers for the lesson notebooks:  from cudalab.workbook import *"""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import torch

from cudalab.utils import benchmark, sync

__all__ = ["np", "torch", "dev", "benchmark", "sync", "compile_kernel", "cu", "check", "gbps",
           "T4_PEAK_GBPS", "T4_PEAK_FP32_TFLOPS", "T4_PEAK_FP16_TFLOPS"]

T4_PEAK_GBPS, T4_PEAK_FP32_TFLOPS, T4_PEAK_FP16_TFLOPS = 320, 8.1, 65

if torch.cuda.is_available():
    dev = torch.device("cuda")
    print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
else:
    dev = torch.device("cpu")
    print("⚠️  No CUDA GPU. On Colab: Runtime -> Change runtime type -> T4 GPU, then rerun this cell.")


def _cupy():
    try:
        import cupy
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "cupy-cuda12x"], check=True)
        import cupy
    return cupy


def compile_kernel(src: str, name: str, options=()):
    """Compile CUDA C (functions marked extern "C") in ~1 s with NVRTC (via CuPy).

    Launch:  kernel((grid_x, grid_y), (block_x, block_y), (arg1, arg2, ...))
    Pass tensors as cu(t), ints as np.int32(v), floats as np.float32(v).
    """
    return _cupy().RawKernel(src, name, options=tuple(options))


def cu(t: torch.Tensor):
    """Zero-copy CuPy view of a contiguous torch CUDA tensor, to pass into a kernel."""
    assert t.is_cuda and t.is_contiguous(), "need a contiguous CUDA tensor"
    return _cupy().asarray(t)


def check(got: torch.Tensor, expected: torch.Tensor, rtol: float = 1e-4, atol: float = 1e-4) -> bool:
    ok = got.shape == expected.shape and torch.allclose(got, expected, rtol=rtol, atol=atol)
    if ok:
        print("✅ correct")
    elif got.shape != expected.shape:
        print(f"❌ wrong shape: {tuple(got.shape)} vs expected {tuple(expected.shape)}")
    else:
        print(f"❌ wrong: max abs error {(got - expected).abs().max().item():.3e}")
    return ok


def gbps(nbytes: float, ms: float) -> float:
    return nbytes / ms / 1e6
