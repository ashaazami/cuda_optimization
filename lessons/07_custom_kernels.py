"""Lesson 07 - Write your own GPU kernels.  (CUDA -> .cu files, Apple -> .metal files)

Same algorithms, two languages:
    cudalab/kernels/*.cu          (NVIDIA CUDA C++)
    cudalab/metal_kernels/*.metal (Apple Metal Shading Language)
Read each pair side by side. The concepts map almost 1:1 (see README table).

Usage:
    python lessons/07_custom_kernels.py              # auto-pick backend
    python lessons/07_custom_kernels.py metal        # force one
"""
import sys

import torch

from cudalab import benchmark, print_header
from cudalab.kernels_api import get_kernels

K, backend = get_kernels(sys.argv[1] if len(sys.argv) > 1 else None)
device = torch.device("cuda" if backend == "cuda" else "mps")
print(f"backend: {backend}   device: {device}")
if backend == "cuda":
    print("(first run compiles the .cu files with nvcc: ~1 min, then cached)")


def row(name, ms, extra=""):
    print(f"  {name:<24}{ms:>9.3f} ms  {extra}")


# ---------------------------------------------------------------------------
print_header("A. Vector add - indexing, launch config")
n = 1 << 25
a = torch.randn(n, device=device)
b = torch.randn(n, device=device)
torch.testing.assert_close(K.vector_add(a, b), a + b)
gbs = lambda ms: f"{3 * n * 4 / ms / 1e6:7.1f} GB/s"
row("torch a+b", ms := benchmark(lambda: a + b, device=device), gbs(ms))
for tpb in [32, 64, 128, 256, 512, 1024]:
    row(f"ours, {tpb} threads/block", ms := benchmark(lambda: K.vector_add(a, b, tpb), device=device), gbs(ms))
row("ours, grid-stride", ms := benchmark(lambda: K.vector_add_grid_stride(a, b), device=device), gbs(ms))
print("  A memory-bound kernel can match PyTorch: it just has to saturate bandwidth.")

# ---------------------------------------------------------------------------
print_header("B. Matmul - coalescing, shared memory tiling")
N = 2048
A = torch.randn(N, N, device=device)
B = torch.randn(N, N, device=device)
ref = A @ B
tf = lambda ms: f"{2 * N**3 / ms / 1e9:7.2f} TFLOP/s"
for name in ["matmul_uncoalesced", "matmul_naive", "matmul_tiled"]:
    fn = getattr(K, name)
    torch.testing.assert_close(fn(A, B), ref, rtol=1e-3, atol=1e-2)
    row(name, ms := benchmark(lambda: fn(A, B), device=device, iters=10, warmup=2), tf(ms))
row("torch (cuBLAS / MPS)", ms := benchmark(lambda: A @ B, device=device, iters=10), tf(ms))
print("  The gap to the vendor library comes from register tiling, vectorized loads,")
print("  double buffering, and tensor cores / simdgroup_matrix. Try closing it!")

# ---------------------------------------------------------------------------
print_header("C. Reduction - atomics, shared-memory tree, warp shuffles")
x = torch.randn(1 << 24, device=device)
ref = x.sum()
for name in ["sum_atomic", "sum_shared", "sum_warp"]:
    fn = getattr(K, name)
    got = fn(x)
    ms = benchmark(lambda: fn(x), device=device)
    row(name, ms, f"value {got.item():+.2f} (torch {ref.item():+.2f})")
row("torch x.sum()", benchmark(lambda: x.sum(), device=device))
print("  Note: float atomics happen in a nondeterministic order -> tiny run-to-run differences.")

# ---------------------------------------------------------------------------
print_header("D. Fused softmax - block reductions + fusion")
for cols in [128, 1024, 8192]:
    X = torch.randn(4096, cols, device=device)
    torch.testing.assert_close(K.softmax(X), X.softmax(-1), rtol=1e-4, atol=1e-5)
    unfused = lambda: (lambda e: e / e.sum(-1, keepdim=True))((X - X.max(-1, keepdim=True).values).exp())
    print(f"  cols={cols}")
    row("  ours (1 fused kernel)", benchmark(lambda: K.softmax(X), device=device))
    row("  torch.softmax", benchmark(lambda: X.softmax(-1), device=device))
    row("  naive torch ops", benchmark(unfused, device=device))

print("""
TRY THIS (edit the kernel files, then rerun - Metal recompiles instantly)
  1. Matmul: make each thread compute a 4x4 block of C (register tiling). Speedup?
  2. Matmul: change TILE to 16. Faster or slower? Why? (occupancy vs reuse)
  3. Reduction: in sum_shared, swap to 'interleaved' addressing (if tid % (2*stride) == 0).
     Measure the warp-divergence penalty.
  4. Softmax: implement 'online softmax' (max and sum in ONE pass over the row).
  5. vector_add: load float4 instead of float (vectorized memory access).
""")
