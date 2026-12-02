"""Compile the .metal files and expose them with the same API as the CUDA extensions.

Uses torch.mps.compile_shader (PyTorch >= 2.6). Call signature of a compiled kernel:
    lib.kernel_name(*tensors_and_scalars, threads=<total threads>, group_size=<threadgroup size>)
`threads` is the TOTAL number of threads in the grid (like CUDA blocks * threadsPerBlock),
`group_size` is the threadgroup size (like CUDA threadsPerBlock).
"""
from __future__ import annotations

import functools
from pathlib import Path

import torch

KERNEL_DIR = Path(__file__).parent / "metal_kernels"


def _ceil_to(x: int, m: int) -> int:
    return (x + m - 1) // m * m


@functools.cache
def compile_metal(name: str):
    return torch.mps.compile_shader((KERNEL_DIR / f"{name}.metal").read_text())


def _check(*ts: torch.Tensor) -> None:
    for t in ts:
        assert t.device.type == "mps" and t.dtype == torch.float32 and t.is_contiguous(), \
            "expected contiguous float32 MPS tensors"


# ---- vector add -------------------------------------------------------------
def vector_add(a, b, threads_per_group: int = 256):
    _check(a, b)
    out = torch.empty_like(a)
    compile_metal("vector_add").vector_add(out, a, b, a.numel(), threads=a.numel(), group_size=threads_per_group)
    return out


def vector_add_grid_stride(a, b, total_threads: int = 1 << 16):
    _check(a, b)
    out = torch.empty_like(a)
    compile_metal("vector_add").vector_add_grid_stride(out, a, b, a.numel(), threads=total_threads, group_size=256)
    return out


# ---- matmul -----------------------------------------------------------------
TILE = 32


def _matmul(kernel: str, A, B, transpose_grid: bool = False):
    A, B = A.contiguous(), B.contiguous()
    _check(A, B)
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    C = torch.empty(M, N, device=A.device)
    # Round the grid up to whole tiles so every threadgroup is complete (the tiled kernel needs that).
    gx, gy = (_ceil_to(M, TILE), _ceil_to(N, TILE)) if transpose_grid else (_ceil_to(N, TILE), _ceil_to(M, TILE))
    getattr(compile_metal("matmul"), kernel)(A, B, C, M, N, K, threads=(gx, gy), group_size=(TILE, TILE))
    return C


def matmul_uncoalesced(A, B):
    return _matmul("matmul_uncoalesced", A, B, transpose_grid=True)


def matmul_naive(A, B):
    return _matmul("matmul_naive", A, B)


def matmul_tiled(A, B):
    return _matmul("matmul_tiled", A, B)


# ---- reduction --------------------------------------------------------------
def sum_atomic(x):
    _check(x)
    out = torch.zeros(1, device=x.device)
    compile_metal("reduction").sum_atomic(x, out, x.numel(), threads=x.numel(), group_size=256)
    return out[0]


def sum_shared(x, group: int = 256):
    _check(x)
    out = torch.zeros(1, device=x.device)
    groups = (x.numel() + 2 * group - 1) // (2 * group)
    compile_metal("reduction").sum_shared(x, out, x.numel(), threads=groups * group, group_size=group)
    return out[0]


def sum_simd(x, total_threads: int = 1 << 16):
    _check(x)
    out = torch.zeros(1, device=x.device)
    total = min(total_threads, _ceil_to(x.numel(), 256))
    compile_metal("reduction").sum_simd(x, out, x.numel(), threads=total, group_size=256)
    return out[0]


# ---- softmax ----------------------------------------------------------------
def softmax(x):
    x = x.contiguous()
    _check(x)
    rows, cols = x.shape
    y = torch.empty_like(x)
    group = min(1024, _ceil_to(cols, 32))
    compile_metal("softmax").softmax(x, y, cols, threads=rows * group, group_size=group)
    return y
