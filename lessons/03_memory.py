"""Lesson 03 - Memory: layout, the caching allocator, host<->device transfers.  (CUDA, MPS)"""
import torch

from cudalab import benchmark, get_device, has_cuda, print_header

device = get_device()


def allocated_mb() -> float:
    if device.type == "cuda":
        return torch.cuda.memory_allocated() / 2**20
    if device.type == "mps":
        return torch.mps.current_allocated_memory() / 2**20
    return float("nan")


print_header("1. Strides and contiguity")
x = torch.randn(4096, 4096, device=device)
xt = x.t()  # no copy: just swaps the strides
print(f"  x.stride()={x.stride()}  xt.stride()={xt.stride()}  xt.is_contiguous()={xt.is_contiguous()}")
print(f"  x.sum(dim=1)  (contiguous rows): {benchmark(lambda: x.sum(dim=1), device=device):.3f} ms")
print(f"  xt.sum(dim=1) (strided rows):    {benchmark(lambda: xt.sum(dim=1), device=device):.3f} ms")
print(f"  xt.contiguous() (a real copy):   {benchmark(lambda: xt.contiguous(), device=device):.3f} ms")
print("  PyTorch picks a reduction strategy per layout, so the two sums may cost the same,")
print("  but the explicit copy is real traffic. Your own kernels get no such help: threads in")
print("  a warp want NEIGHBOURING addresses (coalescing) - see matmul_uncoalesced in lesson 07.")

print_header("2. The caching allocator")
print(f"  allocated before: {allocated_mb():8.1f} MB")
big = torch.empty(256 * 2**20 // 4, device=device)  # 256 MB
print(f"  after 256MB alloc:{allocated_mb():8.1f} MB")
del big
print(f"  after del:        {allocated_mb():8.1f} MB")
if device.type == "cuda":
    print(f"  but reserved:     {torch.cuda.memory_reserved() / 2**20:8.1f} MB  <- kept in PyTorch's cache")
    print("  cudaMalloc is slow, so PyTorch keeps freed blocks for reuse. nvidia-smi shows 'reserved'.")
    print("  Try: print(torch.cuda.memory_summary())")

print_header("3. Host -> device transfers")
if device.type == "cpu":
    print("  (skipped on CPU)")
else:
    cpu = torch.randn(64 * 2**20 // 4)  # 64 MB
    ms = benchmark(lambda: cpu.to(device), device=device, iters=20)
    print(f"  pageable  64MB -> {device}: {ms:7.2f} ms  ({64 / 1024 / ms * 1e3:.1f} GB/s)")
    if has_cuda():
        pinned = cpu.pin_memory()
        ms = benchmark(lambda: pinned.to(device, non_blocking=True), device=device, iters=20)
        print(f"  pinned    64MB -> cuda: {ms:7.2f} ms  ({64 / 1024 / ms * 1e3:.1f} GB/s)")
        print("  Pinned (page-locked) memory allows DMA and async copies that overlap compute.")
        print("  DataLoader(pin_memory=True) + .to(device, non_blocking=True) uses this.")
    else:
        print("  Apple Silicon has UNIFIED memory: CPU and GPU share the same DRAM, so there is")
        print("  no PCIe bus. On NVIDIA, PCIe (~25-60 GB/s) is far slower than GPU DRAM (~1-3 TB/s).")

print("""
TRY THIS
  - Time x[:, ::2].sum() vs x[::2].sum(). Explain the difference with strides.
  - On CUDA: compare pageable vs pinned for 1MB, 16MB, 256MB.
""")
