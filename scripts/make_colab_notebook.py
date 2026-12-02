"""Build notebooks/colab_cuda.ipynb.

Re-run after changing this script:   uv run python scripts/make_colab_notebook.py
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent


cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(keepends=True)})

md("""
# cudalab on Colab: real CUDA on a real NVIDIA GPU

This notebook runs the CUDA side of the project: compiles the `.cu` kernels, tests them,
and runs the lessons that need NVIDIA (07 custom kernels, 09 streams/graphs, 10 Triton).

**Before you start:** `Runtime → Change runtime type → T4 GPU → Save`.

Works in Colab in the browser, or in VS Code with the Google Colab extension (Select Kernel → Colab → GPU).
""")

md("## 1. Check the GPU")
code("""
!nvidia-smi
!nvcc --version | tail -2
import torch
assert torch.cuda.is_available(), "No GPU! Runtime -> Change runtime type -> T4 GPU"
p = torch.cuda.get_device_properties(0)
print(f"{p.name} | compute capability {p.major}.{p.minor} | {p.multi_processor_count} SMs | {p.total_memory/1e9:.1f} GB")
print("torch", torch.__version__, "| CUDA", torch.version.cuda)
""")

md("""
## 2. Get the project code

Clones the project from GitHub into `/content/cuda_optimization`.
If it's already there (you re-ran the notebook), it pulls the latest changes instead.
""")
code("""
import os, pathlib, subprocess

REPO_URL = "https://github.com/ashaazami/cuda_optimization.git"
ROOT = pathlib.Path("/content") if pathlib.Path("/content").exists() else pathlib.Path.cwd()
PROJECT = ROOT / "cuda_optimization"

if (PROJECT / ".git").exists():
    subprocess.run(["git", "-C", str(PROJECT), "pull", "--ff-only"], check=True)
else:
    subprocess.run(["git", "clone", REPO_URL, str(PROJECT)], check=True)

os.chdir(PROJECT)
print("working in", os.getcwd())
!ls
""")

md("## 3. Install\nColab already has PyTorch with CUDA; this adds the project, `ninja` (for compiling kernels), `numba` and `pytest`.")
code("!pip install -q -e . pytest")

md("""
## 4. Compile and test the CUDA kernels

First run compiles the four `.cu` files with `nvcc` (~1-2 min total), then they're cached.
If a kernel fails to compile, rerun with `VERBOSE=1` to see the full nvcc output:
`!VERBOSE=1 python -c "from cudalab.ext import load_kernel; load_kernel('matmul')"`
""")
code("!pytest -q")

md("## 5. Lessons\nEach lesson is a plain script; read it in `lessons/` alongside the output. Exercises are at the end of each.")

lessons = [
    ("01_async_execution", "GPU work is queued asynchronously; sync points; launch overhead."),
    ("02_roofline", "Memory-bound vs compute-bound. Compare against the T4's peak: ~320 GB/s, ~8 TFLOP/s fp32, ~65 TFLOP/s fp16 tensor cores."),
    ("03_memory", "Strides, the caching allocator, and **pinned vs pageable** host->GPU copies (not visible on a Mac)."),
    ("04_profiler", "`torch.profiler` with real CUDA kernel times. Download `traces/lesson04.json` and open it at https://ui.perfetto.dev."),
    ("05_fusion_compile", "`torch.compile` fusion. Generates Triton kernels; the cell after this one shows you the code."),
    ("06_mixed_precision", "fp32 vs fp16 vs bf16 vs TF32. Note: the T4 (Turing) has fast fp16 but no TF32/fast bf16."),
    ("07_custom_kernels", "**Your CUDA kernels** vs PyTorch/cuBLAS: vector add, matmul (uncoalesced/naive/tiled), reductions, fused softmax."),
    ("08_cuda_simulator", "Numba CUDA simulator (CPU). Here you can also run it on the real GPU - see the cell after it."),
    ("09_streams_and_graphs", "Copy/compute overlap with streams; CUDA graphs to remove launch overhead."),
    ("10_triton", "Block-level GPU kernels written in Python."),
]
for name, desc in lessons:
    md(f"### Lesson {name[:2]}: {name[3:].replace('_', ' ')}\n{desc}")
    code(f"!python lessons/{name}.py")
    if name.startswith("05"):
        code("# See the Triton kernel torch.compile generated for the gelu function (last ~60 lines of the log)\n"
             "!TORCH_LOGS=output_code python lessons/05_fusion_compile.py 2>&1 | grep -A 40 '@triton.jit' | head -60")
    if name.startswith("08"):
        code("# Same kernels, compiled for the real GPU instead of simulated\n!NUMBA_ENABLE_CUDASIM=0 python lessons/08_cuda_simulator.py")

md("""
## 6. Playground: raw CUDA, no PyTorch

Write a `.cu` file in a cell with `%%writefile`, compile with `nvcc`, run it.
`-arch=native` targets whatever GPU you got (sm_75 on a T4).
""")
code(r'''
%%writefile /content/playground.cu
#include <cstdio>
#include <cuda_runtime.h>

__global__ void hello() {
    printf("block %d, thread %d (warp %d)\n", blockIdx.x, threadIdx.x, threadIdx.x / 32);
}

__global__ void saxpy(int n, float a, const float* x, float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

int main() {
    hello<<<2, 4>>>();
    cudaDeviceSynchronize();

    const int n = 1 << 24;
    float *x, *y;
    cudaMallocManaged(&x, n * sizeof(float));   // unified memory: accessible from CPU and GPU
    cudaMallocManaged(&y, n * sizeof(float));
    for (int i = 0; i < n; ++i) { x[i] = 1.f; y[i] = 2.f; }

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    saxpy<<<(n + 255) / 256, 256>>>(n, 3.f, x, y);  // warmup (also migrates pages to GPU)
    cudaEventRecord(start);
    saxpy<<<(n + 255) / 256, 256>>>(n, 3.f, x, y);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms; cudaEventElapsedTime(&ms, start, stop);

    cudaError_t err = cudaGetLastError();
    printf("saxpy: %s, y[0]=%.1f (expect 11.0), %.3f ms, %.1f GB/s\n",
           cudaGetErrorString(err), y[0], ms, 3.0 * n * sizeof(float) / ms / 1e6);
    cudaFree(x); cudaFree(y);
}
''')
code("!nvcc -O3 -arch=native /content/playground.cu -o /content/playground && /content/playground")

md("""
## 7. Debugging and profiling tools

**compute-sanitizer** catches out-of-bounds accesses, races and uninitialized memory - errors
that a GPU otherwise reports silently or not at all.
""")
code("!compute-sanitizer --tool memcheck /content/playground 2>&1 | tail -5")

md("""
**Nsight Compute (`ncu`)**: per-kernel hardware metrics (memory throughput, occupancy, stalls).
Cloud VMs often block GPU performance counters; if you see `ERR_NVGPUCTRPERM`, it's not
available here - use `torch.profiler` (lesson 04) or a rented GPU with full access.
""")
code("!ncu --section SpeedOfLight /content/playground 2>&1 | tail -25 || echo 'ncu not available on this runtime'")

md("""
## 8. Edit a kernel and re-run

1. Open `cudalab/kernels/matmul.cu` in Colab's file browser (left sidebar), edit, save (`Ctrl+S`).
   (Note: re-running section 2 does `git pull`, which may conflict with edits made here.)
2. Re-run the cells below. PyTorch notices the source changed and recompiles automatically.

Ideas: change `TILE` to 16, add register tiling (each thread computes 4 outputs), try `float4` loads in `vector_add.cu`.
Changes on Colab are **lost when the runtime ends** - copy them back to your repo.
""")
code("!pytest -q -k matmul && python lessons/07_custom_kernels.py 2>&1 | sed -n '/B. Matmul/,/C. Reduction/p'")

md("""
## Saving your work

The runtime is temporary. Before closing:
- **git:** `!git diff > /content/my_changes.patch`, download it, and `git apply` it on your Mac
  (pushing from Colab needs a GitHub token), or
- **download:** `from google.colab import files; files.download("cudalab/kernels/matmul.cu")`

Then `Runtime → Disconnect and delete runtime` to free the GPU.
""")

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:02d}"
out = ROOT / "notebooks" / "colab_cuda.ipynb"
out.write_text(json.dumps(nb, indent=1))
print(f"wrote {out.relative_to(ROOT)}: {len(cells)} cells")
