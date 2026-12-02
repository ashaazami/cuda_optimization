"""Lesson 08 - Write real CUDA-model kernels on ANY machine with Numba's CUDA simulator.

The simulator runs each CUDA thread as a Python thread on the CPU. It is extremely
slow (do not benchmark with it!), but semantics are faithful: threadIdx, blockIdx,
shared memory, syncthreads, atomics. And you can print() and use a debugger inside a kernel.

On a real NVIDIA GPU, delete the env var below and the same code compiles to PTX.
"""
import os

os.environ.setdefault("NUMBA_ENABLE_CUDASIM", "1")  # must be set BEFORE importing numba.cuda

import numpy as np
from numba import cuda, float32

from cudalab import print_header

SIM = os.environ["NUMBA_ENABLE_CUDASIM"] == "1"
print(f"running on: {'CUDA simulator (CPU)' if SIM else 'real GPU'}")

# ---------------------------------------------------------------------------
print_header("1. Who am I? Thread/block indexing")


@cuda.jit
def whoami(out):
    tx = cuda.threadIdx.x
    bx = cuda.blockIdx.x
    bw = cuda.blockDim.x
    i = bx * bw + tx  # same as cuda.grid(1)
    if i < out.shape[0]:
        out[i] = bx * 100 + tx


out = np.zeros(10, dtype=np.int32)
whoami[3, 4](out)  # kernel[blocks, threads_per_block](args)
print(f"  launched 3 blocks x 4 threads over 10 elements -> {out}")
print("  (value = block*100 + thread). Note the 2 idle threads in block 2.")

# ---------------------------------------------------------------------------
print_header("2. A race condition, and how atomics fix it")


@cuda.jit
def racy_count(counter):
    counter[0] += 1  # read-modify-write: NOT atomic


@cuda.jit
def atomic_count(counter):
    cuda.atomic.add(counter, 0, 1)


for k in (racy_count, atomic_count):
    c = np.zeros(1, dtype=np.int32)
    k[4, 32](c)
    print(f"  {k.__name__:<13} 128 threads incremented -> {c[0]}")
print("  The simulator may not show lost updates. On a real GPU racy_count gives garbage.")

# ---------------------------------------------------------------------------
print_header("3. Shared memory + syncthreads: block-level reduction")
TPB = 32


@cuda.jit
def block_sum(x, partial):
    s = cuda.shared.array(TPB, dtype=float32)  # one copy per block
    tid = cuda.threadIdx.x
    i = cuda.grid(1)
    s[tid] = x[i] if i < x.shape[0] else 0.0
    cuda.syncthreads()
    stride = TPB // 2
    while stride > 0:
        if tid < stride:
            s[tid] += s[tid + stride]
        cuda.syncthreads()  # remove this line and see what breaks
        stride //= 2
    if tid == 0:
        partial[cuda.blockIdx.x] = s[0]


x = np.random.randn(1000).astype(np.float32)
blocks = (x.size + TPB - 1) // TPB
partial = np.zeros(blocks, dtype=np.float32)
block_sum[blocks, TPB](x, partial)
print(f"  sum of block partials = {partial.sum():.4f}   numpy = {x.sum():.4f}")

# ---------------------------------------------------------------------------
print_header("4. Tiled matmul (same algorithm as kernels/matmul.cu)")
T = 8


@cuda.jit
def matmul_tiled(A, B, C):
    As = cuda.shared.array((T, T), dtype=float32)
    Bs = cuda.shared.array((T, T), dtype=float32)
    tx, ty = cuda.threadIdx.x, cuda.threadIdx.y
    row = cuda.blockIdx.y * T + ty
    col = cuda.blockIdx.x * T + tx
    M, K = A.shape
    N = B.shape[1]
    acc = float32(0.0)
    for t in range((K + T - 1) // T):
        As[ty, tx] = A[row, t * T + tx] if row < M and t * T + tx < K else 0.0
        Bs[ty, tx] = B[t * T + ty, col] if t * T + ty < K and col < N else 0.0
        cuda.syncthreads()
        for k in range(T):
            acc += As[ty, k] * Bs[k, tx]
        cuda.syncthreads()
    if row < M and col < N:
        C[row, col] = acc


A = np.random.randn(20, 12).astype(np.float32)
B = np.random.randn(12, 17).astype(np.float32)
C = np.zeros((20, 17), dtype=np.float32)
grid = ((17 + T - 1) // T, (20 + T - 1) // T)
matmul_tiled[grid, (T, T)](A, B, C)
print(f"  max |ours - numpy| = {np.abs(C - A @ B).max():.2e}")

print("""
TRY THIS
  - Put print(cuda.threadIdx.x, ...) inside a kernel (simulator only) to trace execution.
  - Delete a cuda.syncthreads() in block_sum or matmul_tiled. What goes wrong?
  - Index out of bounds on purpose: the simulator raises an IndexError, a real GPU
    silently corrupts memory (use compute-sanitizer there).
""")
