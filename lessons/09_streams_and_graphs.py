"""Lesson 09 - CUDA streams and CUDA graphs.  (CUDA only)

Streams: independent queues of work. Kernels/copies on different streams may overlap.
Graphs:  record a sequence of kernel launches once, replay it with ONE launch.
         This kills the CPU launch overhead you measured in lesson 01.
"""
import torch

from cudalab import benchmark, print_header, require_cuda

require_cuda("lesson 09")
dev = torch.device("cuda")

print_header("1. Overlapping copy and compute with streams")
host = torch.randn(64 * 2**20 // 4).pin_memory()  # pinned memory is required for async copies
A = torch.randn(4096, 4096, device=dev)
copy_stream = torch.cuda.Stream()


def serial():
    _ = A @ A
    _ = host.to(dev, non_blocking=True)


def overlapped():
    with torch.cuda.stream(copy_stream):
        d = host.to(dev, non_blocking=True)
    _ = A @ A                                        # runs concurrently on the default stream
    torch.cuda.current_stream().wait_stream(copy_stream)  # sync before using d
    d.record_stream(torch.cuda.current_stream())      # tell the allocator d is used on this stream
    return d


print(f"  serial:     {benchmark(serial):.3f} ms")
print(f"  overlapped: {benchmark(overlapped):.3f} ms")
print("  Look at it in the profiler (lesson 04) or nsys: two rows running in parallel.")

print_header("2. CUDA graphs: remove launch overhead")
x = torch.randn(1024, device=dev)


def many_small_ops(t):
    for _ in range(200):
        t = t * 1.0001 + 0.0001
    return t


static_in = x.clone()
s = torch.cuda.Stream()  # warm up on a side stream (required before capture)
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3):
        many_small_ops(static_in)
torch.cuda.current_stream().wait_stream(s)

g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    static_out = many_small_ops(static_in)  # recorded, not executed


def replay():
    g.replay()  # 400 kernels, ONE launch
    return static_out


torch.testing.assert_close(replay(), many_small_ops(static_in))
print(f"  eager (400 launches): {benchmark(lambda: many_small_ops(x)):.3f} ms")
print(f"  graph replay:         {benchmark(replay):.3f} ms")
print("  To feed new data: static_in.copy_(new_x); g.replay(). Shapes must stay fixed.")
print("  torch.compile(mode='reduce-overhead') does this for you automatically.")
