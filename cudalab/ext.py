"""JIT-compile the .cu files in cudalab/kernels into importable Python modules.

First build takes ~30-60s; results are cached in ~/.cache/torch_extensions.
Set VERBOSE=1 to see the nvcc command line.
"""
from __future__ import annotations

import functools
import os
from pathlib import Path

KERNEL_DIR = Path(__file__).parent / "kernels"


@functools.cache
def load_kernel(name: str):
    from torch.utils.cpp_extension import load

    return load(
        name=f"cudalab_{name}",
        sources=[str(KERNEL_DIR / f"{name}.cu")],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],  # -lineinfo: source lines in Nsight Compute
        verbose=os.environ.get("VERBOSE") == "1",
    )
