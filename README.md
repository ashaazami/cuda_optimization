# cudalab: learn GPU programming & CUDA through PyTorch

A hands-on playground: runnable lessons, guided practice notebooks, hand-written kernels
(naive → optimized), and correctness tests. Works on **NVIDIA (CUDA)** and on **Apple Silicon (Metal)**:
every custom kernel exists in both languages so you can compare them side by side.

## Two ways to work

| | **Mac / local** (Apple GPU via Metal) | **NVIDIA GPU** (Google Colab, free T4) |
|---|---|---|
| What you run | the lesson **scripts** in `lessons/` | the guided **notebooks** in `notebooks/` |
| Covers | lessons 01-08 (PyTorch-level ideas, Metal kernels, CUDA simulator) | everything, including real CUDA, streams, Triton and Nsight tools |
| Start with | `uv sync` → `uv run python lessons/01_async_execution.py` | open `notebooks/00_setup.ipynb` on a T4 runtime |

### Mac / local setup

Needs Python ≥ 3.10 (pinned to 3.12 in `.python-version`) and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                        # creates .venv with torch, numba, ninja, pytest
uv run pytest                                  # check the kernels on whatever GPU you have (Metal or CUDA)
uv run python lessons/01_async_execution.py    # run lessons in order
uv run python lessons/07_custom_kernels.py metal   # force a backend: cuda | metal
```

### Colab setup (NVIDIA)

1. Open a notebook from `notebooks/` in [Colab](https://colab.research.google.com) or in VS Code with the
   **Google Colab** extension.
2. Pick a GPU runtime: Colab `Runtime → Change runtime type → T4 GPU`; VS Code `Select Kernel → Colab → New server → GPU`.
3. Run the **⚙️ Setup** cell at the top. It clones this repo (or `git pull`s if already there), installs it,
   and loads the helpers. Every notebook has it, so you can open any lesson directly.
4. Run `00_setup.ipynb` once: the first `pytest` compiles the `.cu` kernels with `nvcc` (3-6 min on Colab's 2 CPU cores,
   then cached). Expect `32 passed`.

With the VS Code extension, the notebook runs on Colab but VS Code's *terminal* is still your Mac, so run GPU
scripts from notebook cells: `!python lessons/07_custom_kernels.py`.

## Learning path

| # | Topic | Big idea | Script (Mac) | Notebook (Colab) |
|---|-------|----------|:---:|:---:|
| 01 | `async_execution` | GPU ops are queued asynchronously; sync points; launch overhead | ✅ | ✅ |
| 02 | `roofline` | Memory-bound vs compute-bound; GB/s and TFLOP/s | ✅ | ✅ |
| 03 | `memory` | Strides/contiguity, caching allocator, host↔device copies, pinned memory | ✅ | ✅ |
| 04 | `profiler` | `torch.profiler`, Perfetto traces | ✅ | ✅ |
| 05 | `fusion_compile` | Kernel fusion with `torch.compile` | ✅ | ✅ |
| 06 | `mixed_precision` | fp16/bf16/TF32, Tensor Cores, autocast | ✅ | ✅ |
| 07 | `custom_kernels` | **Write kernels**: vector add, matmul (coalescing, tiling), reduction (atomics, shared mem, warp shuffles), fused softmax, transpose & bank conflicts | ✅ Metal | ✅ CUDA |
| 08 | `cuda_simulator` | CUDA programming model in Python (Numba); races, `syncthreads`, atomics | ✅ | ✅ |
| 09 | `streams_and_graphs` | CUDA streams (overlap), CUDA graphs | — | ✅ |
| 09b | `synchronization` | Events, cross-stream waits, `non_blocking` races, multithreaded producer/consumer | — | ✅ |
| 10 | `triton` | Block-level kernels in Python (what `torch.compile` generates) | — | ✅ |
| 11 | `debugging_tools` | `compute-sanitizer`, Nsight Compute | — | ✅ |

**Scripts** print a demo and end with a **TRY THIS** list. **Notebooks** turn each lesson into a workbook:
🤔 predict → ▶ run → 🛠 fill in the `TODO`s (auto-checked ✅/❌) → 💡 collapsed solutions → 🧪 playground.
The CUDA C exercises compile in ~1 s with CuPy (installed automatically if missing).

**Tip:** keep your exercise answers on a local branch (e.g. `git switch -c my-answers`) so `main` stays the blank
practice version. Pull in new lessons with `git fetch && git merge origin/main`.

## Layout

```
cudalab/                     the Python package
  utils.py                   device selection + correct GPU benchmarking (CUDA events / sync)
  kernels/*.cu               CUDA C++ kernels, JIT-compiled with nvcc by ext.py
  metal_kernels/*.metal      the same kernels in Metal, compiled by metal.py
  kernels_api.py             get_kernels(): one Python API for either backend
  workbook.py                helpers for the notebooks (compile_kernel via CuPy, check, gbps, ...)
lessons/                     runnable lesson scripts, 01-10
notebooks/                   guided Colab workbooks: 00_setup, 01-11 (+ 09b)
tests/                       correctness vs PyTorch on every available backend
scripts/
  make_colab_notebook.py     generates notebooks/ (never overwrites notebooks you've edited; --force to)
  strip_notebook_outputs.py  git filter: notebook outputs never get committed
```

**Notebook outputs are never committed.** `.gitattributes` runs `scripts/strip_notebook_outputs.py` on the way
into git; your local copy keeps its outputs. After a fresh clone, enable the filter once:

```bash
git config filter.stripoutputs.clean "python3 scripts/strip_notebook_outputs.py"
git config filter.stripoutputs.smudge cat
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

## Other NVIDIA options

Any Linux machine with an NVIDIA GPU works: **Lambda, RunPod, Vast.ai, Modal** rent GPUs by the hour
(~$0.20-0.50 for a T4/A10-class card). Clone the repo, `uv sync`, `uv run pytest`, and use VS Code's
**Remote-SSH** extension for a full editor + terminal on the GPU machine. The `.cu` files compile with `nvcc`
the first time they're used (set `VERBOSE=1` to see the command).

### NVIDIA profiling tools

```bash
# Timeline: kernels, copies, streams, CPU gaps
nsys profile -o traces/l07 python lessons/07_custom_kernels.py

# Per-kernel deep dive: memory throughput, occupancy, stalls, per-source-line hot spots
ncu --set full -k regex:matmul_tiled -c 1 -o traces/tiled python lessons/07_custom_kernels.py

# Catch out-of-bounds accesses and races
compute-sanitizer python lessons/07_custom_kernels.py
```

Cloud notebooks (Colab) often block GPU performance counters, so `ncu` may not work there. Rented machines usually allow it.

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
