"""Lesson 06 - Precision: fp32 vs tf32 vs fp16 vs bf16.  (CUDA, MPS)

Tensor Cores (NVIDIA) do low-precision matmuls many times faster than fp32.
Half-size dtypes also halve memory traffic for memory-bound ops.
"""
import torch

from cudalab import benchmark, get_device, print_header

device = get_device()
N = 4096
print_header(f"{N}x{N} matmul throughput on {device}")

dtypes = [torch.float32, torch.float16, torch.bfloat16]
for dt in dtypes:
    try:
        A = torch.randn(N, N, device=device, dtype=dt)
        B = torch.randn(N, N, device=device, dtype=dt)
        ms = benchmark(lambda: A @ B, device=device, iters=20)
        print(f"  {str(dt):<16} {ms:8.3f} ms   {2 * N**3 / ms / 1e9:8.1f} TFLOP/s")
    except (RuntimeError, TypeError) as e:
        print(f"  {str(dt):<16} not supported: {e}")

if device.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True  # fp32 storage, tf32 tensor-core math (Ampere+)
    A = torch.randn(N, N, device=device)
    B = torch.randn(N, N, device=device)
    ms = benchmark(lambda: A @ B, device=device, iters=20)
    print(f"  {'fp32 (TF32 on)':<16} {ms:8.3f} ms   {2 * N**3 / ms / 1e9:8.1f} TFLOP/s")
    torch.backends.cuda.matmul.allow_tf32 = False

print_header("Accuracy cost")
A = torch.randn(1024, 1024, device=device, dtype=torch.float64 if device.type != "mps" else torch.float32)
ref = (A @ A).float()
for dt in dtypes:
    out = (A.to(dt) @ A.to(dt)).float()
    print(f"  {str(dt):<16} max rel err: {((out - ref).abs().max() / ref.abs().max()).item():.2e}")

if device.type == "mps":
    print("  (MPS has no float64, so the reference is fp32 itself -> fp32 error shows 0)")

print_header("Autocast: mixed precision in a training step")
model = torch.nn.Linear(4096, 4096).to(device)
x = torch.randn(512, 4096, device=device)
with torch.autocast(device_type=device.type, dtype=torch.bfloat16 if device.type == "cuda" else torch.float16):
    y = model(x)
print(f"  params dtype: {model.weight.dtype}, output dtype under autocast: {y.dtype}")
print("  Weights stay fp32 (master copy); matmuls run in low precision.")

print("""
TRY THIS
  - Why is bf16 preferred over fp16 for training? (Hint: exponent bits, overflow.)
  - Time a large elementwise add in fp32 vs bf16. Is it 2x? Why?
""")
