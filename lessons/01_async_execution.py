"""Lesson 01 - The GPU is asynchronous.  (runs on: CUDA, MPS)

Big idea: when Python calls a GPU op, the CPU just *enqueues* a kernel and moves on.
The GPU executes the queue later. That's why naive timing lies, and why .item(),
.cpu(), print(tensor) etc. are hidden synchronization points.
"""
import time

import torch

from cudalab import get_device, print_header, sync
from cudalab.utils import describe_gpu

device = get_device()
print_header("Your device")
describe_gpu()
if device.type == "cpu":
    print("No GPU found - this lesson is much more interesting on a GPU.")

x = torch.randn(4096, 4096, device=device)
for _ in range(3):  # warm up (first call pays for kernel selection / allocation)
    x @ x
sync(device)

print_header("1. Timing WITHOUT synchronizing (wrong)")
t0 = time.perf_counter()
for _ in range(20):
    y = x @ x
t1 = time.perf_counter()
print(f"  20 matmuls 'took' {(t1 - t0) * 1e3:8.2f} ms   <- only the time to QUEUE them")
sync(device)

print_header("2. Timing WITH synchronizing (right)")
t0 = time.perf_counter()
for _ in range(20):
    y = x @ x
sync(device)
t1 = time.perf_counter()
print(f"  20 matmuls took   {(t1 - t0) * 1e3:8.2f} ms   <- real GPU time")

print_header("3. Hidden syncs")
t0 = time.perf_counter()
for _ in range(20):
    y = x @ x
    _ = y[0, 0].item()  # .item() must wait for the result -> CPU stalls each iteration
t1 = time.perf_counter()
print(f"  with .item() inside the loop: {(t1 - t0) * 1e3:8.2f} ms")
print("  The CPU can no longer run ahead of the GPU. In training loops, avoid")
print("  loss.item() every step; accumulate on the GPU and read it occasionally.")

print_header("4. Launch overhead: many tiny kernels vs one big one")
small = torch.randn(1000, device=device)
n_ops = 2000


def many_small():
    z = small
    for _ in range(n_ops):
        z = z + 1
    return z


def one_big():
    return small + n_ops


for fn in (many_small, one_big):
    fn(); sync(device)
    t0 = time.perf_counter(); fn(); sync(device)
    print(f"  {fn.__name__:12s} {(time.perf_counter() - t0) * 1e3:8.2f} ms")
print("  Each launch costs a few microseconds no matter how little work it does.")
print("  -> This is why kernel FUSION (lesson 05) and CUDA graphs (lesson 09) matter.")

print("""
TRY THIS
  - Change the matrix size in step 1/2. When does queueing time ~= compute time?
  - In step 4, raise n_ops. Estimate the per-launch overhead in microseconds.
""")
