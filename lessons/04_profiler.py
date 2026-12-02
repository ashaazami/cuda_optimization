"""Lesson 04 - Profiling with torch.profiler.  (CUDA, MPS, CPU)

Always measure before optimizing. The profiler shows which kernels run, how long
they take, and the CPU-side gaps between them.
Open the exported trace at https://ui.perfetto.dev (drag and drop the .json file).
"""
from pathlib import Path

import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile, record_function

from cudalab import get_device, print_header, sync

device = get_device()
model = nn.Sequential(
    nn.Linear(1024, 4096), nn.GELU(),
    nn.Linear(4096, 4096), nn.GELU(),
    nn.Linear(4096, 1024),
).to(device)
x = torch.randn(256, 1024, device=device)
opt = torch.optim.AdamW(model.parameters())


def step():
    with record_function("forward"):
        loss = model(x).square().mean()
    with record_function("backward"):
        loss.backward()
    with record_function("optimizer"):
        opt.step()
        opt.zero_grad(set_to_none=True)


for _ in range(3):
    step()
sync(device)

activities = [ProfilerActivity.CPU]
if device.type == "cuda":
    activities.append(ProfilerActivity.CUDA)
# (On MPS, GPU kernels show up as CPU-side ops; use Xcode Instruments' "Metal System Trace" for GPU detail.)

with profile(activities=activities, record_shapes=True, profile_memory=True) as prof:
    for _ in range(5):
        step()
    sync(device)

sort_key = "cuda_time_total" if device.type == "cuda" else "cpu_time_total"
print_header(f"Top ops by {sort_key}")
print(prof.key_averages().table(sort_by=sort_key, row_limit=15))

Path("traces").mkdir(exist_ok=True)
prof.export_chrome_trace("traces/lesson04.json")
print("Trace written to traces/lesson04.json -> open in https://ui.perfetto.dev")

print("""
TRY THIS
  - In the trace, find the gaps between GPU kernels. Those are CPU overhead.
  - Which takes longer: forward, backward, or optimizer? Why is backward ~2x forward?
  - Try torch.optim.AdamW(..., fused=True) on CUDA and compare the optimizer section.
  - On CUDA, go deeper with the NVIDIA tools (see README): nsys and ncu.
""")
