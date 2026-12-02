"""Lesson 10 - Triton: write GPU kernels in Python.  (NVIDIA/AMD GPUs; Linux)

Triton is what torch.compile generates. You program at the BLOCK level (a whole
tile of data per program instance) instead of the thread level; the compiler
handles coalescing, shared memory, and warp-level details.
Compare with the CUDA versions in cudalab/kernels/.
"""
from cudalab import benchmark, print_header, require_cuda

require_cuda("lesson 10")

import torch
import triton
import triton.language as tl

dev = torch.device("cuda")


@triton.jit
def add_kernel(a_ptr, b_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)                     # ~ blockIdx.x
    offs = pid * BLOCK + tl.arange(0, BLOCK)   # a vector of indices: the whole block at once
    mask = offs < n                            # ~ the `if (i < n)` bounds check
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, a + b, mask=mask)


def add(a, b):
    out = torch.empty_like(a)
    n = a.numel()
    add_kernel[(triton.cdiv(n, 1024),)](a, b, out, n, BLOCK=1024)
    return out


@triton.jit
def softmax_kernel(x_ptr, y_ptr, cols, stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)                     # one program per row, like softmax.cu
    offs = tl.arange(0, BLOCK)
    mask = offs < cols
    x = tl.load(x_ptr + row * stride + offs, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)                  # block reductions are one-liners
    e = tl.exp(x)
    tl.store(y_ptr + row * stride + offs, e / tl.sum(e, axis=0), mask=mask)


def softmax(x):
    rows, cols = x.shape
    y = torch.empty_like(x)
    softmax_kernel[(rows,)](x, y, cols, x.stride(0), BLOCK=triton.next_power_of_2(cols))
    return y


print_header("vector add")
a = torch.randn(1 << 25, device=dev)
b = torch.randn_like(a)
torch.testing.assert_close(add(a, b), a + b)
print(f"  triton {benchmark(lambda: add(a, b)):.3f} ms   torch {benchmark(lambda: a + b):.3f} ms")

print_header("softmax")
X = torch.randn(4096, 2048, device=dev)
torch.testing.assert_close(softmax(X), X.softmax(-1))
print(f"  triton {benchmark(lambda: softmax(X)):.3f} ms   torch {benchmark(lambda: X.softmax(-1)):.3f} ms")

print("""
TRY THIS
  - Write a fused 'x * 2 + 1 then relu' kernel and compare with lesson 02's unfused time.
  - Follow the official Triton matmul tutorial and use @triton.autotune.
  - TRITON_INTERPRET=1 runs Triton kernels on CPU for debugging (needs Linux to install).
""")
