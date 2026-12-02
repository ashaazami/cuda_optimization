"""Shared helpers: device selection and *correct* GPU benchmarking."""
from __future__ import annotations

import statistics
import sys
import time
from typing import Callable

import torch


def has_cuda() -> bool:
    return torch.cuda.is_available()


def get_device() -> torch.device:
    """Best available device: CUDA > Apple MPS > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def require_cuda(lesson: str) -> None:
    """Exit politely when a lesson needs a real NVIDIA GPU."""
    if not has_cuda():
        print(
            f"[{lesson}] needs an NVIDIA GPU with CUDA - none found.\n"
            "Run it on Colab / a cloud GPU (see README: 'Running on a GPU')."
        )
        sys.exit(0)


def sync(device: torch.device | str | None = None) -> None:
    """Block until all queued GPU work is done.

    GPU kernels launch *asynchronously*: Python returns as soon as the kernel is
    queued. Without a sync, a timer measures launch overhead, not compute.
    """
    device = torch.device(device) if device is not None else get_device()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def benchmark(
    fn: Callable[[], object],
    warmup: int = 10,
    iters: int = 50,
    device: torch.device | str | None = None,
) -> float:
    """Median runtime of fn() in milliseconds.

    On CUDA we time with CUDA events, which are recorded *on the GPU stream*
    and so measure real kernel time. Elsewhere we fall back to perf_counter + sync.
    """
    device = torch.device(device) if device is not None else get_device()

    for _ in range(warmup):  # warmup: JIT, cuDNN autotune, allocator caching, clocks
        fn()
    sync(device)

    times = []
    if device.type == "cuda":
        for _ in range(iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
    else:
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            sync(device)
            times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


def print_header(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def describe_gpu() -> None:
    if not has_cuda():
        print(f"No CUDA. Using: {get_device()}")
        return
    p = torch.cuda.get_device_properties(0)
    print(f"GPU:                {p.name}")
    print(f"Compute capability: {p.major}.{p.minor}")
    print(f"SMs:                {p.multi_processor_count}")
    print(f"Memory:             {p.total_memory / 1e9:.1f} GB")
    print(f"CUDA (torch build): {torch.version.cuda}")
