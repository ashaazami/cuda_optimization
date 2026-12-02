"""Lesson 05 - Kernel fusion with torch.compile.  (CUDA best; MPS/CPU partial)

Eager PyTorch launches one kernel per op, and each one reads and writes DRAM.
torch.compile (TorchInductor) fuses chains of ops into single kernels. On CUDA it
generates *Triton* code, which you can read.

See the generated kernels:  TORCH_LOGS=output_code python lessons/05_fusion_compile.py
"""
import math

import torch

from cudalab import benchmark, get_device, print_header

device = get_device()


def gelu_tanh(x):  # 8-ish elementwise ops in eager mode
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))))


def layer(x, w, b):
    return gelu_tanh(x @ w + b)


x = torch.randn(1 << 24, device=device)
X = torch.randn(4096, 4096, device=device)
W = torch.randn(4096, 4096, device=device)
B = torch.randn(4096, device=device)

print_header(f"Eager vs compiled on {device}")
try:
    gelu_c = torch.compile(gelu_tanh)
    layer_c = torch.compile(layer)
    gelu_c(x); layer_c(X, W, B)  # first call compiles: can take a while
except Exception as e:  # noqa: BLE001
    print(f"torch.compile not available here: {type(e).__name__}: {e}")
    raise SystemExit(0)

for name, eager, compiled, args in [
    ("gelu (elementwise)", gelu_tanh, gelu_c, (x,)),
    ("matmul+bias+gelu", layer, layer_c, (X, W, B)),
]:
    e = benchmark(lambda: eager(*args), device=device)
    c = benchmark(lambda: compiled(*args), device=device)
    print(f"  {name:<20} eager {e:8.3f} ms   compiled {c:8.3f} ms   speedup {e / c:5.2f}x")
    torch.testing.assert_close(eager(*args), compiled(*args), rtol=1e-3, atol=1e-3)

print("""
WHY: gelu eager = ~8 kernels, each streaming 64 MB in and out. Compiled = 1 kernel.
Memory-bound op -> time is proportional to bytes moved -> big speedup.
The matmul is compute-bound (cuBLAS/MPS already optimal); only the epilogue gets fused.

TRY THIS
  - Run with TORCH_LOGS=output_code and read the generated Triton kernel (on CUDA).
  - torch.compile(mode="max-autotune") on CUDA: autotunes the matmul tiles too.
""")
