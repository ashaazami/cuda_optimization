"""Lesson 02 - Memory-bound vs compute-bound (the roofline).  (runs on: CUDA, MPS, CPU)

Every kernel is limited by either
  - memory bandwidth (bytes/s moved to and from DRAM), or
  - compute throughput (FLOP/s).
Arithmetic intensity = FLOPs / bytes moved. Low intensity -> memory-bound.
Elementwise ops (add, relu, gelu) have intensity < 1 and are ALWAYS memory-bound.
Big matmuls have intensity ~N/6 and become compute-bound.
"""
import torch

from cudalab import benchmark, get_device, print_header

device = get_device()
print(f"device: {device}")

print_header("1. Bandwidth: elementwise ops (memory-bound)")
print(f"  {'op':<12}{'size':>12}{'time ms':>10}{'GB/s':>10}")
for n in [1 << 16, 1 << 20, 1 << 24, 1 << 26]:
    a = torch.randn(n, device=device)
    b = torch.randn(n, device=device)
    for name, fn, bytes_moved in [
        ("copy", lambda: a.clone(), 2 * n * 4),     # read a, write out
        ("add", lambda: a + b, 3 * n * 4),          # read a, b, write out
    ]:
        ms = benchmark(fn, device=device)
        print(f"  {name:<12}{n:>12,}{ms:>10.3f}{bytes_moved / ms / 1e6:>10.1f}")
print("  Small sizes: launch overhead dominates. Large sizes: approach peak DRAM bandwidth.")

print_header("2. Throughput: matmul (compute-bound when large)")
print(f"  {'N':>6}{'time ms':>10}{'TFLOP/s':>10}{'intensity':>11}")
for N in [128, 512, 1024, 2048, 4096]:
    A = torch.randn(N, N, device=device)
    B = torch.randn(N, N, device=device)
    ms = benchmark(lambda: A @ B, device=device, iters=20)
    flops = 2 * N**3
    intensity = flops / (3 * N * N * 4)
    print(f"  {N:>6}{ms:>10.3f}{flops / ms / 1e9:>10.2f}{intensity:>11.1f}")

print_header("3. Same FLOPs, different speed: fusion")
x = torch.randn(1 << 24, device=device)
unfused = lambda: ((x * 2) + 1).relu()  # 3 kernels: 3 reads + 3 writes of x-sized tensors
ms = benchmark(unfused, device=device)
print(f"  x*2+1 then relu, unfused: {ms:.3f} ms  (~{6 * x.numel() * 4 / ms / 1e6:.0f} GB/s effective traffic)")
print("  A fused kernel would read x once and write once: ~3x less traffic -> ~3x faster.")
print("  See lesson 05 (torch.compile) and 07 (write it yourself).")

print("""
TRY THIS
  - Look up your GPU's peak bandwidth & FLOP/s. How close does each op get?
  - Plot TFLOP/s vs N. Where does the matmul curve flatten (the 'ridge point')?
  - Repeat section 2 with dtype=torch.float16 / bfloat16.
""")
