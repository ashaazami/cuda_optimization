# cudalab: learn GPU programming & CUDA through PyTorch

A hands-on playground: runnable lessons, hand-written kernels (naive → optimized),
and correctness tests. Works on **NVIDIA (CUDA)** and on **Apple Silicon (Metal)**:
every custom kernel exists in both languages so you can compare them side by side.

## Setup

```bash
uv sync                       # creates .venv with torch, numba, pytest
uv run pytest                 # verify kernels on whatever GPU you have
uv run python lessons/01_async_execution.py
```

## Learning path

| # | Lesson | Big idea | Mac | NVIDIA |
|---|--------|----------|:---:|:---:|
| 01 | `async_execution` | GPU ops are queued asynchronously; sync points; launch overhead | ✅ | ✅ |
| 02 | `roofline` | Memory-bound vs compute-bound; GB/s and TFLOP/s | ✅ | ✅ |
| 03 | `memory` | Strides/contiguity, caching allocator, host↔device copies, pinned memory | ✅ | ✅ |
| 04 | `profiler` | `torch.profiler`, Perfetto traces | ✅ | ✅ |
| 05 | `fusion_compile` | Kernel fusion with `torch.compile` | ✅ | ✅ |
| 06 | `mixed_precision` | fp16/bf16/TF32, tensor cores, autocast | ✅ | ✅ |
| 07 | `custom_kernels` | **Write kernels**: vector add, matmul (coalescing, tiling), reduction (atomics, shared mem, warp shuffles), fused softmax | ✅ Metal | ✅ CUDA |
| 08 | `cuda_simulator` | Real CUDA programming model on the CPU via Numba; races, `syncthreads` | ✅ | ✅ |
| 09 | `streams_and_graphs` | CUDA streams (overlap), CUDA graphs | — | ✅ |
| 10 | `triton` | Block-level kernels in Python (what `torch.compile` generates) | — | ✅ |

Each lesson ends with a **TRY THIS** section of exercises.

## Layout

```
cudalab/
  utils.py            device selection + correct GPU benchmarking (CUDA events / sync)
  kernels/*.cu        CUDA C++ kernels  (JIT-compiled by cudalab/ext.py via nvcc)
  metal_kernels/*.metal  the same kernels in Metal (compiled by cudalab/metal.py)
  kernels_api.py      get_kernels() -> same Python API on either backend
lessons/              run in order
tests/                correctness vs PyTorch, on every available backend
```

## Is the abstraction the same on Mac vs NVIDIA?

**Mostly yes.** Both are SIMT GPUs, and the programming model maps almost 1:1:

| Concept | CUDA (NVIDIA) | Metal (Apple) |
|---|---|---|
| Kernel | `__global__ void f(...)` | `kernel void f(...)` |
| Thread group | block (`blockDim`) | threadgroup (`threads_per_threadgroup`) |
| Global thread id | `blockIdx.x*blockDim.x+threadIdx.x` | `[[thread_position_in_grid]]` |
| Local thread id | `threadIdx` | `[[thread_position_in_threadgroup]]` |
| Group id | `blockIdx` | `[[threadgroup_position_in_grid]]` |
| Lockstep unit | warp (32) | SIMD-group (32 on Apple GPUs) |
| On-chip scratchpad | `__shared__` | `threadgroup` |
| Barrier | `__syncthreads()` | `threadgroup_barrier(mem_flags::mem_threadgroup)` |
| Warp shuffle | `__shfl_down_sync` | `simd_shuffle_down` |
| Warp reduce | manual (or CUB) | built-in `simd_sum`, `simd_max` |
| Atomics | `atomicAdd` | `atomic_fetch_add_explicit` |
| Matrix units | Tensor Cores (`wmma`/`mma`) | `simdgroup_matrix` |
| Profiler | Nsight Systems / Nsight Compute | Xcode Instruments (Metal System Trace) |

**What's different (and what only NVIDIA can teach you):**
- **Memory**: NVIDIA GPUs have their own HBM/GDDR behind PCIe, so host↔device copies,
  pinned memory and copy/compute overlap matter a lot. Apple uses *unified memory* (no copies).
- **Hardware specifics**: SM count, occupancy, register-file limits, L2 behavior, Tensor Core
  instructions (`mma.sync`, `wgmma`), TMA, and async copies (`cp.async`) are NVIDIA-specific.
  These are the details of serious CUDA tuning.
- **Ecosystem**: Triton, CUTLASS, cuBLAS, NCCL, Nsight, CUDA graphs, and streams exist only on NVIDIA.

So: learn the **model** (indexing, coalescing, shared-memory tiling, reductions, fusion,
roofline) on your Mac. Move to an NVIDIA GPU for **CUDA-specific tuning and tools**.

## Running on an NVIDIA GPU

**Easiest: the lesson notebooks in `notebooks/`.** Open them in Colab (browser) or in VS Code with the
Google Colab extension, on a T4 GPU:

- `00_setup.ipynb`: check the GPU, get the project, compile and test the CUDA kernels. Run first.
- `01_…` to `11_…`: one guided workbook per lesson. 🤔 predict → ▶ run → 🛠 fill in `TODO`s (auto-checked ✅/❌)
  → 💡 collapsed solutions → 🧪 playground. Lesson 07 has you write CUDA C kernels (ReLU, fusion, transpose with
  shared memory and bank conflicts, matmul tiling, warp-shuffle reductions), compiled in ~1 s with CuPy.

`09b_synchronization.ipynb` is step-by-step practice for events, streams, `non_blocking` races and multithreaded
producers/consumers, built so every missing sync shows a ❌ every time.

Each notebook has its own setup cell, so you can open any of them directly.
Regenerate them after editing `scripts/make_colab_notebook.py`.

Notebook **outputs are never committed**: a git filter (`.gitattributes` + `scripts/strip_notebook_outputs.py`)
strips them on the way into git, and your local copy keeps them. After a fresh clone, enable it once:
```bash
git config filter.stripoutputs.clean "python3 scripts/strip_notebook_outputs.py"
git config filter.stripoutputs.smudge cat
```

Any Linux box with an NVIDIA GPU works. Cheapest ways to get one:

- **Google Colab** (free T4): Runtime → Change runtime type → GPU, then
  ```bash
  !git clone <your-repo-url> cudalab && cd cudalab && pip install -e . pytest
  !cd cudalab && python lessons/07_custom_kernels.py
  ```
- **Lambda / RunPod / Vast.ai / Modal**: rent a GPU by the hour, then `uv sync` and you're set.

The `.cu` files compile with `nvcc` the first time you use them (needs the CUDA toolkit,
which those images already have). Set `VERBOSE=1` to see the compile command.

### NVIDIA profiling tools

```bash
# Timeline: kernels, copies, streams, CPU gaps
nsys profile -o traces/l07 python lessons/07_custom_kernels.py

# Per-kernel deep dive: memory throughput, occupancy, stalls, per-source-line hot spots
ncu --set full -k regex:matmul_tiled -c 1 -o traces/tiled python lessons/07_custom_kernels.py

# Catch out-of-bounds accesses and races
compute-sanitizer python lessons/07_custom_kernels.py
```

## Videos to watch alongside the lessons

Main source: the **GPU MODE** YouTube channel, run by PyTorch core developers:
[youtube.com/@GPUMODE](https://www.youtube.com/@GPUMODE), with slides and code at
[github.com/gpu-mode/lectures](https://github.com/gpu-mode/lectures). Watch in this order:

**1. The mental model**
- **Stanford CS149 (2023), Lecture 7: GPU architecture and CUDA programming**:
  [youtube.com/watch?v=qQTDF0CBoxE](https://www.youtube.com/watch?v=qQTDF0CBoxE). Threads, warps, blocks, memory. *(lessons 01, 07)*
- **GPU MODE Lecture 1: Profiling and integrating CUDA kernels in PyTorch**. How PyTorch ops become kernels. *(lessons 04, 07)*

**2. How GPUs compute and use memory**
- **GPU MODE Lecture 3: Getting started with CUDA** *(lesson 07)*
- **GPU MODE Lecture 4: Intro to compute and memory architecture** *(lessons 02, 03)*
- **GPU MODE Lecture 5: Going further with CUDA for Python programmers** *(lessons 07, 08)*

**3. Making it fast**
- **GPU MODE Lecture 8: CUDA performance checklist**:
  [youtube.com/watch?v=SGhfUhlowB4](https://www.youtube.com/watch?v=SGhfUhlowB4) *(lessons 02, 07)*
- **GPU MODE Lecture 18: Fused kernels**. Why fewer, fused kernels win. *(lesson 05, exercise 7.2)*
- **GPU MODE Lecture 12: Flash Attention**. Attention without building the full T×T matrix. *(online-softmax challenge, lesson 07)*
- **Stanford LLM course: GPU kernels & Triton lecture**. A hand-written GELU vs PyTorch's fused kernel. *(lesson 05)*

**4. Triton and torch.compile**
- **GPU MODE Lecture 14: Practitioner's guide to Triton** *(lesson 10)*
- **GPU MODE Lecture 29: Triton internals**. What torch.compile / Inductor generates and how it lowers to PTX. *(lessons 05, 10)*

**5. Deeper: instruction sets and multi-GPU**
- **GPU MODE Lecture 37: Introduction to SASS & GPU microarchitecture**. PTX vs SASS.
- **GPU MODE Lecture 17: GPU collective communication (NCCL)**. Multi-GPU training.
- **GPU MODE Lecture 39: TorchTitan**. Large-scale PyTorch training.

Lectures without a direct link are on the GPU MODE channel (search by lecture number) and in the lectures repo.

## Where to go next

1. Close the matmul gap: register tiling → vectorized `float4` loads → double buffering →
   Tensor Cores. (Good reference: Simon Boehm, *How to Optimize a CUDA Matmul Kernel*.)
2. Implement FlashAttention (online softmax plus tiling) in Triton.
3. Read the Triton kernels that `TORCH_LOGS=output_code` prints for your own models.
4. Books: *Programming Massively Parallel Processors* (Hwu, Kirk, El Hajj); NVIDIA's CUDA C++
   Programming Guide.
