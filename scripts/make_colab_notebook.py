"""Build the lesson notebooks in notebooks/: 00_setup + one guided workbook per lesson.

Re-run after changing this script:   uv run python scripts/make_colab_notebook.py
Notebooks you have edited locally are skipped (pass --force to overwrite them).
"""
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks"
cells: list = []
current: str | None = None
written: list = []
skipped: list = []
FORCE = "--force" in sys.argv   # overwrite notebooks even if you edited them


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s=""):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})


def solution(src, note=""):
    note = f"\n{note.strip()}\n" if note else ""
    md(f"<details><summary>💡 <b>Solution</b> (try first!)</summary>\n\n```python\n{src.strip()}\n```\n{note}\n</details>")


SETUP = r"""
# ⚙️ Setup: run first (safe to re-run). Gets the project, installs it, loads helpers.
import os, pathlib, subprocess, sys
REPO_URL = "https://github.com/ashaazami/cuda_optimization.git"
if pathlib.Path("/content").exists():                       # Google Colab
    PROJECT = pathlib.Path("/content/cuda_optimization")
    if (PROJECT / ".git").exists():
        subprocess.run(["git", "-C", str(PROJECT), "pull", "-q", "--ff-only"])
    else:
        subprocess.run(["git", "clone", "-q", REPO_URL, str(PROJECT)], check=True)
else:                                                       # local Jupyter (notebook lives in <project>/notebooks)
    here = pathlib.Path.cwd()
    PROJECT = here.parent if (here.parent / "pyproject.toml").exists() else here
os.chdir(PROJECT)
sys.path.insert(0, str(PROJECT))
from importlib.metadata import PackageNotFoundError, version
try:
    version("cudalab")                                      # already installed?
except PackageNotFoundError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", ".", "pytest"], check=True)

from cudalab.workbook import *   # torch, np, dev, benchmark, sync, compile_kernel, cu, check, gbps, T4_* peaks
"""

HOWTO = """
**How this notebook works:** 🤔 **predict** first (write your guess down) → ▶ **run** the demo →
🛠 fill in the **`TODO`s** (a check prints ✅ or ❌) → 💡 open a **solution** only if stuck → 🧪 **play** at the end.
"""

PLAY = {
    "01_async_execution": ["Change the matrix size in `time_gpu(lambda: x @ x)`: at what size does launch overhead stop mattering?",
                           "Time the *first* call of a new op vs later calls. What is the first call paying for?",
                           "Measure `torch.cuda.synchronize()` itself when the GPU is idle."],
    "02_roofline": ["Measure bandwidth of `x.sum()`, `x * 2`, `x.clone()` for 2^26 floats. Which gets closest to peak?",
                    "Find the matmul size N where TFLOP/s reaches 80% of its maximum.",
                    "Try a skinny matmul: (8192 x 64) @ (64 x 8192). Memory- or compute-bound?"],
    "03_memory": ["`print(torch.cuda.memory_summary())` after allocating and freeing a few big tensors.",
                  "Does `non_blocking=True` do anything *without* pinned memory? Measure it.",
                  "`torch.cuda.empty_cache()`: what changes in `memory_reserved()`?"],
    "04_profiler": ["Profile a small CNN (`torchvision.models.resnet18()`): which kernels dominate?",
                    "Wrap parts of your code in `torch.profiler.record_function('name')` and find them in the table.",
                    "Export a trace with `prof.export_chrome_trace('t.json')` and open it at https://ui.perfetto.dev."],
    "05_fusion_compile": ["Compile a softmax written by hand (exp / sum). Compare to `torch.softmax`.",
                          "`torch.compile(fn, mode='max-autotune')` on a matmul+bias+relu. Faster?",
                          "Call a compiled fn with different shapes and run with `TORCH_LOGS=recompiles`."],
    "06_mixed_precision": ["`torch.tensor(70000., dtype=torch.float16)`: what happens? Now bfloat16?",
                           "Sum 1e6 copies of 0.1 in fp16 vs fp32. Why does fp16 go wrong?",
                           "Run a training step under `torch.autocast('cuda', dtype=torch.float16)` with `GradScaler`."],
    "07_custom_kernels": ["Write a `leaky_relu(x, alpha)` kernel taking a float argument (`np.float32`).",
                          "In Exercise 7.1, try threads = 32, 64, 1024. Benchmark each.",
                          "Vectorize Exercise 7.2: load `float4` (4 floats per thread). Faster?",
                          "Write a 2D kernel that adds two matrices using `blockIdx.y` / `threadIdx.y`."],
    "08_cuda_simulator": ["Build the shared-memory histogram from the 8.2 challenge and compare speed.",
                          "Write a Numba matmul kernel and compare against `cudalab/kernels/matmul.cu`.",
                          "Set `NUMBA_ENABLE_CUDASIM=1` *in a fresh script* and add `print()` inside a kernel."],
    "09_streams_and_graphs": ["Run two independent matmuls on two streams. Do they overlap? Check with the profiler.",
                              "Capture your Exercise 9.1 model manually with `torch.cuda.graph` and replay it.",
                              "What happens if you change the input *shape* after graph capture?"],
    "09b_synchronization": ["Remove `busy()` from Step 3. Does the race still happen? Run it 20 times and count.",
                            "Double buffering: two pinned buffers; fill one on the CPU while the other is being copied.",
                            "Stream priorities: `torch.cuda.Stream(priority=-1)`. Does high-priority work finish before queued busy work?"],
    "10_triton": ["Add `@triton.autotune` over BLOCK sizes 256 / 512 / 1024 / 2048 to Exercise 10.1.",
                  "Write a Triton row-sum kernel (one program per row) and compare with your CUDA 7.5.",
                  "Port the fused LayerNorm idea from lesson 04 to Triton."],
    "11_debugging_tools": ["Write a kernel with a shared-memory race (remove a `__syncthreads()`) and run "
                           "`compute-sanitizer --tool racecheck`.",
                           "Run `compute-sanitizer --tool initcheck` on a kernel that reads uninitialized memory.",
                           "If `ncu` works here, profile `transpose_naive` vs `transpose_tiled` from lesson 07."],
}


def save():
    global cells
    if current is None:
        return
    if current in PLAY:
        md("---\n## 🧪 Playground\nYour space to experiment. Ideas:\n" + "\n".join(f"- {i}" for i in PLAY[current]))
        code("# your experiments here\n")
        code()
        code()
    if current != "00_setup":
        cells[1:1] = [{"cell_type": "markdown", "metadata": {}, "source": HOWTO.strip("\n").splitlines(keepends=True)},
                      {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                       "source": SETUP.strip("\n").splitlines(keepends=True)}]
    nb = {"cells": cells,
          "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i:03d}"
    path = OUT / f"{current}.ipynb"
    if _has_local_edits(path) and not FORCE:
        skipped.append(path.name)       # never clobber the user's answers / outputs
        return
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    written.append(path.name)


def _has_local_edits(path) -> bool:
    """True if the notebook exists and differs from the committed version (your answers, outputs)."""
    if not path.exists():
        return False
    if any(c.get("outputs") for c in json.loads(path.read_text()).get("cells", [])):
        return True     # has run outputs (git ignores them via the strip filter, but they're yours)
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(path)], cwd=ROOT, capture_output=True).returncode == 0
    if not tracked:
        return True     # untracked existing file: treat as yours
    return subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(path)], cwd=ROOT).returncode != 0


def start(name):
    """Finish the previous notebook and begin a new one."""
    global cells, current
    save()
    cells, current = [], name


# =============================================================================
start("00_setup")
md("""
# 00 · Setup: start here

Run this notebook once to check the GPU, get the project, and compile + test the CUDA kernels.
Then open the lesson notebooks in order: `01_async_execution.ipynb` … `11_debugging_tools.ipynb`.

**GPU:** Colab `Runtime → Change runtime type → T4 GPU` (VS Code: Select Kernel → Colab → New server → GPU).
""")
md("### 1. Check the GPU")
code("""
!nvidia-smi
import torch
assert torch.cuda.is_available(), "No GPU! Runtime -> Change runtime type -> T4 GPU"
p = torch.cuda.get_device_properties(0)
print(f"{p.name} | compute capability {p.major}.{p.minor} | {p.multi_processor_count} SMs | {p.total_memory/1e9:.1f} GB")
""")
md("### 2. Get and install the project\nEvery lesson notebook starts with this same cell, so it's safe to run anywhere.")
code(SETUP)
md("### 3. Compile and test the CUDA kernels\nFirst run compiles the `.cu` files: 3-6 minutes on Colab's 2 CPU cores. Expect `32 passed`.")
code("!pytest -q")
md("""
### Running the lesson scripts directly
Every lesson is also a plain Python script in `lessons/`. In a notebook cell: `!python lessons/07_custom_kernels.py`.
On your Mac terminal: `uv run python lessons/07_custom_kernels.py` (uses the Apple GPU / Metal).
With the VS Code Colab extension, VS Code's *terminal* is your Mac, so run GPU scripts from notebook cells with `!`.
""")

# =============================================================================
start("01_async_execution")
md("""
# Lesson 01: The GPU is asynchronous

**🎯 Goal:** understand that Python only *queues* GPU work, why naive timing lies, and what launch overhead is.

**📖 Read:** `lessons/01_async_execution.py`

**🤔 Predict:**
1. Timing 20 big matmuls *without* `torch.cuda.synchronize()`: bigger or smaller than with it? By how much?
2. Does calling `.item()` inside the loop make it slower? Why?
3. 2000 tiny `z + 1` ops vs one `z + 2000`: how big is the gap?
""")
code("!python lessons/01_async_execution.py")
md("""
**✅ What you should see:** unsynced timing is ~100x+ smaller (you timed the *queueing*). `.item()` forces
the CPU to wait for the GPU every iteration. 2000 tiny kernels cost several ms although each does almost nothing.
""")

md("""
#### 🛠 Exercise 1.1: Time GPU code correctly with CUDA events
CUDA events are timestamps recorded *on the GPU stream*. Fill in the 3 TODOs.
""")
code('''
def time_gpu(fn, iters=20):
    """Average milliseconds per call of fn(), measured with CUDA events."""
    fn()  # warmup
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    # TODO 1: record `start` on the GPU stream
    for _ in range(iters):
        fn()
    # TODO 2: record `end`
    # TODO 3: make the CPU wait until the GPU reaches `end`
    return start.elapsed_time(end) / iters


x = torch.randn(4096, 4096, device=dev)
mine, ref = time_gpu(lambda: x @ x), benchmark(lambda: x @ x)
print(f"yours: {mine:.3f} ms   reference: {ref:.3f} ms")
print("✅ close enough" if abs(mine - ref) / ref < 0.25 else "❌ way off")
''')
solution('''
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
''', "Without `end.synchronize()`, `elapsed_time` would be read before the GPU got there (PyTorch raises an error).")

md("""
#### 🛠 Exercise 1.2: Measure kernel launch overhead
Each `t.add_(1)` on a 1-element tensor launches one kernel that does almost no work.
So the total time is ≈ N × (launch overhead).
""")
code('''
t = torch.zeros(1, device=dev)
N = 1000

def tiny_ops():
    for _ in range(N):
        t.add_(1)

ms = time_gpu(tiny_ops, iters=5)
per_launch_us = None  # TODO: microseconds per kernel launch, from ms and N
if per_launch_us is not None:
    print(f"{per_launch_us:.1f} µs per launch")
    print("✅ plausible" if 2 < per_launch_us < 50 else "🤔 check your units (1 ms = 1000 µs)")
''')
solution("per_launch_us = ms * 1000 / N",
         "Typically 5-10 µs. **Question:** if a kernel does 2 µs of real work, what fraction of time is wasted? "
         "(This is why fusion, lesson 05, and CUDA graphs, lesson 09, exist.)")

# =============================================================================
start("02_roofline")
md("""
# Lesson 02: Memory-bound vs compute-bound (the roofline)

**🎯 Goal:** learn to ask "is this kernel limited by memory bandwidth or by math?", the most important question in GPU optimization.

**📖 Read:** `lessons/02_roofline.py`

**🤔 Predict:**
1. `a + b` on 64M floats: the T4 can move 320 GB/s. What's the fastest possible time?
2. Matmul TFLOP/s at N=128 vs N=4096: which is closer to the T4's 8 TFLOP/s fp32 peak?
""")
code("!python lessons/02_roofline.py")
md("""
**✅ What you should see:** small elementwise ops are dominated by launch overhead; large ones reach ~70-90% of 320 GB/s.
Matmul TFLOP/s grows with N because each loaded number is reused more (higher *arithmetic intensity*).
""")

md("""
#### 🛠 Exercise 2.1: Compute achieved bandwidth
`a + b` reads two arrays and writes one. How many bytes move? (float32 = 4 bytes)
""")
code('''
n = 1 << 26
a, b = torch.randn(n, device=dev), torch.randn(n, device=dev)
ms = benchmark(lambda: a + b)
bytes_moved = None  # TODO
if bytes_moved:
    bw = gbps(bytes_moved, ms)
    print(f"{ms:.3f} ms -> {bw:.0f} GB/s = {100 * bw / T4_PEAK_GBPS:.0f}% of T4 peak")
''')
solution("bytes_moved = 3 * n * 4   # read a, read b, write out")

md("""
#### 🛠 Exercise 2.2: Arithmetic intensity and the ridge point
*Intensity* = FLOPs / bytes moved. The *ridge point* = peak FLOP/s ÷ peak bytes/s.
Kernels with intensity **below** the ridge are memory-bound.
""")
code('''
ridge = None            # TODO: T4_PEAK_FP32_TFLOPS * 1e12 / (T4_PEAK_GBPS * 1e9)
intensity_add = None    # TODO: a + b does 1 FLOP per element, moves 12 bytes per element
N = 4096
intensity_matmul = None # TODO: 2*N^3 FLOPs, moves (at least) 3 matrices of N*N floats
if None not in (ridge, intensity_add, intensity_matmul):
    for name, i in [("add", intensity_add), ("matmul", intensity_matmul)]:
        print(f"{name:7s} intensity {i:8.2f} FLOP/B -> {'compute' if i > ridge else 'memory'}-bound (ridge {ridge:.1f})")
''')
solution('''
ridge = T4_PEAK_FP32_TFLOPS * 1e12 / (T4_PEAK_GBPS * 1e9)   # ~25 FLOP/byte
intensity_add = 1 / 12                                      # ~0.08
intensity_matmul = 2 * N**3 / (3 * N * N * 4)               # ~680
''', "Elementwise ops are 300x below the ridge, so making their *math* faster is pointless; only moving fewer bytes helps (fusion!).")

# =============================================================================
start("03_memory")
md("""
# Lesson 03: Memory layout and transfers

**🎯 Goal:** strides and contiguity; the caching allocator; why CPU→GPU copies are slow and how pinned memory helps.

**📖 Read:** `lessons/03_memory.py`

**🤔 Predict:**
1. After `del big`, does `nvidia-smi` show the memory as free?
2. Copying 64 MB CPU→GPU over PCIe: faster or slower than reading 64 MB *on* the GPU (~320 GB/s)?
""")
code("!python lessons/03_memory.py")
md("""
**✅ What you should see:** `memory_allocated` drops after `del`, but `memory_reserved` doesn't. PyTorch keeps freed memory cached.
PCIe copies run at ~3-12 GB/s on Colab, **30-100x slower** than GPU memory. Pinned memory is faster than pageable.
""")

md("""
#### 🛠 Exercise 3.1: Pinned vs pageable across sizes
""")
code('''
for mb in [1, 16, 256]:
    cpu = torch.randn(mb * 2**20 // 4)
    pinned = None  # TODO: a pinned (page-locked) copy of `cpu`
    if pinned is None:
        break
    t_page = benchmark(lambda: cpu.to(dev), iters=10)
    t_pin = benchmark(lambda: pinned.to(dev, non_blocking=True), iters=10)
    print(f"{mb:4d} MB  pageable {mb / 1024 / t_page * 1e3:5.1f} GB/s   pinned {mb / 1024 / t_pin * 1e3:5.1f} GB/s")
''')
solution("pinned = cpu.pin_memory()",
         "Pageable memory must first be copied by the driver into a pinned staging buffer, then DMA'd. "
         "Pinned memory skips that step. That's why `DataLoader(pin_memory=True)` exists.")

md("""
#### 🛠 Exercise 3.2: Strides
Both lines below produce a contiguous copy of the **same number of elements**. Predict which is faster, then run.
""")
code('''
x = torch.randn(8192, 8192, device=dev)
t_rows = benchmark(lambda: x[::2].contiguous())     # every 2nd ROW
t_cols = benchmark(lambda: x[:, ::2].contiguous())  # every 2nd COLUMN
print(f"every 2nd row: {t_rows:.3f} ms   every 2nd column: {t_cols:.3f} ms")
print("strides:", x[::2].stride(), x[:, ::2].stride())
# TODO (think): why the difference? Hint: what does a warp of 32 threads read in each case?
''')
md("""
<details><summary>💡 <b>Answer</b></summary>

Every 2nd row = whole rows are contiguous runs of memory, so neighbouring threads read neighbouring addresses (**coalesced**).
Every 2nd column = threads read every other float, so half of each 32-byte memory transaction is wasted.
The GPU always fetches memory in chunks (32 bytes or more): access patterns decide how much of each fetch is useful.
</details>
""")

# =============================================================================
start("04_profiler")
md("""
# Lesson 04: Profiling

**🎯 Goal:** use `torch.profiler` to see which kernels actually run and how long each takes. Measure before optimizing!

**📖 Read:** `lessons/04_profiler.py`

**🤔 Predict:** in a training step, which takes longer: forward or backward? Roughly by how much?
""")
code("!python lessons/04_profiler.py")
md("""
**✅ What you should see:** backward ≈ 2x forward (it computes gradients for both inputs *and* weights).
GEMM kernels (`sgemm`, `ampere_`/`turing_`/`volta_` names) dominate. Download `traces/lesson04.json` from
the file browser and open it at https://ui.perfetto.dev to see the timeline.
""")

md("""
#### 🛠 Exercise 4.1: Count the kernels in your own code
Below is a hand-written LayerNorm. Profile it, then profile PyTorch's built-in one and compare.
""")
code('''
from torch.profiler import profile, ProfilerActivity
import torch.nn.functional as F

x = torch.randn(4096, 4096, device=dev)

def my_layernorm(x):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) / torch.sqrt(var + 1e-5)

my_layernorm(x); F.layer_norm(x, x.shape[-1:]); sync()  # warmup

with profile(activities=[ProfilerActivity.CUDA]) as prof:
    my_layernorm(x); sync()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))

# TODO: profile F.layer_norm(x, x.shape[-1:]) the same way and print its table
''')
solution('''
with profile(activities=[ProfilerActivity.CUDA]) as prof2:
    F.layer_norm(x, x.shape[-1:]); sync()
print(prof2.key_averages().table(sort_by="cuda_time_total", row_limit=10))
print(f"mine: {benchmark(lambda: my_layernorm(x)):.3f} ms   built-in: {benchmark(lambda: F.layer_norm(x, x.shape[-1:])):.3f} ms")
''', "Yours launches ~7 kernels, each reading/writing the full 64 MB matrix. The built-in is **one fused kernel**. "
     "Same math, several times less memory traffic. Next lesson: get fusion automatically.")

# =============================================================================
start("05_fusion_compile")
md("""
# Lesson 05: Kernel fusion with torch.compile

**🎯 Goal:** see how `torch.compile` fuses chains of ops into one kernel, and read the Triton code it generates.

**📖 Read:** `lessons/05_fusion_compile.py`

**🤔 Predict:** GELU written as ~8 elementwise ops. Speedup from compiling it? (Hint: it's memory-bound.)
""")
code("!python lessons/05_fusion_compile.py")
md("**See the generated kernel**: look for `@triton.jit` and the single `tl.load` / `tl.store` pair:")
code("!TORCH_LOGS=output_code python lessons/05_fusion_compile.py 2>&1 | grep -A 30 '@triton.jit' | head -45")
md("""
**✅ What you should see:** large speedup for GELU (~4-8x), small one for matmul+GELU (the matmul is already
optimal; only the epilogue gets fused). The generated kernel loads `x` once and stores once.
""")

md("#### 🛠 Exercise 5.1: Compile the hand-written LayerNorm from lesson 04\nIt launches ~7 kernels in eager mode. Predict the speedup first.")
code('''
import torch.nn.functional as F
x = torch.randn(4096, 4096, device=dev)

def my_layernorm(x):  # the hand-written LayerNorm from lesson 04
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) / torch.sqrt(var + 1e-5)

my_layernorm_compiled = None  # TODO: torch.compile(...)
if my_layernorm_compiled is not None:
    my_layernorm_compiled(x)  # first call compiles
    check(my_layernorm_compiled(x), my_layernorm(x), atol=1e-4)
    for name, fn in [("eager", my_layernorm), ("compiled", my_layernorm_compiled),
                     ("F.layer_norm", lambda x: F.layer_norm(x, x.shape[-1:]))]:
        print(f"{name:13s} {benchmark(lambda: fn(x)):.3f} ms")
''')
solution("my_layernorm_compiled = torch.compile(my_layernorm)",
         "The compiled version should land close to the hand-written built-in kernel: the compiler did the fusion for you.")

# =============================================================================
start("06_mixed_precision")
md("""
# Lesson 06: Precision and Tensor Cores

**🎯 Goal:** see how fp16 speeds up matmuls (Tensor Cores) and memory-bound ops (half the bytes), and what accuracy you give up.

**📖 Read:** `lessons/06_mixed_precision.py`

**🤔 Predict:** fp16 vs fp32 matmul on a T4: 2x faster? 4x? More?
""")
code("!python lessons/06_mixed_precision.py")
md("""
**✅ What you should see:** fp16 matmul is **many times** faster than fp32 (Tensor Cores: ~65 vs ~8 TFLOP/s peak).
bf16 is *not* fast on the T4 (Turing has no bf16 Tensor Cores; it's emulated). On an A100/L4, it is.
""")

md("#### 🛠 Exercise 6.1: Memory-bound ops in half precision\nPredict: fp16 `a + b` vs fp32. Then fill in the dtype loop.")
code('''
n = 1 << 26
for dtype in []:  # TODO: list the two dtypes to compare
    a, b = torch.randn(n, device=dev, dtype=dtype), torch.randn(n, device=dev, dtype=dtype)
    ms = benchmark(lambda: a + b)
    print(f"{str(dtype):15s} {ms:.3f} ms   {gbps(3 * a.numel() * a.element_size(), ms):.0f} GB/s")
''')
solution("for dtype in [torch.float32, torch.float16]:",
         "~2x faster, but the GB/s stay about the same: it's still memory-bound, just moving half the bytes. "
         "Tensor Cores don't matter here, only bytes do.")

# =============================================================================
start("07_custom_kernels")
md("""
# Lesson 07 ⭐: Write your own CUDA kernels

**🎯 Goal:** understand thread indexing, coalescing, shared memory, and reductions by reading and benchmarking real kernels.

**📖 Read first:** `cudalab/kernels/vector_add.cu`, then `matmul.cu`, `reduction.cu`, `softmax.cu`.
Each file explains its kernels in comments.

**🤔 Predict:**
1. Does the threads-per-block choice (32…1024) matter much for vector add?
2. Rank the matmuls: uncoalesced / naive / tiled / cuBLAS. How far is "tiled" from cuBLAS?
3. Which is fastest: `sum_atomic`, `sum_shared`, `sum_warp`?
""")
code("!python lessons/07_custom_kernels.py")
md("""
**✅ What you should see:** 32 threads/block is noticeably slower (too few warps per SM to hide memory latency);
128-1024 are similar. Matmul: uncoalesced ≪ naive < tiled ≪ cuBLAS (cuBLAS uses register tiling, vectorized loads,
and more). Atomic sum is slowest: millions of threads fighting over one address.

Now write kernels yourself. Every kernel below is CUDA C compiled in ~1 s.
Launch syntax: `kernel((blocks_x, blocks_y), (threads_x, threads_y), (args...))`. Integers must be
`np.int32(...)` and floats `np.float32(...)` to match the C types.
""")

md("""
#### 🛠 Exercise 7.1: Your first kernel, ReLU
Each thread handles one element. Fill in the index, the bounds check, and the grid size.
""")
code('''
relu_src = r"""
extern "C" __global__
void relu(const float* x, float* y, int n) {
    int i = 0;  // TODO: this thread's global index (use blockIdx.x, blockDim.x, threadIdx.x)
    // TODO: only if i < n:  y[i] = fmaxf(x[i], 0.0f);
}
"""
relu = compile_kernel(relu_src, "relu")

n = 1_000_003  # deliberately NOT a multiple of the block size
x = torch.randn(n, device=dev)
y = torch.zeros_like(x)
threads = 256
blocks = 1  # TODO: enough blocks to cover all n elements
relu((blocks,), (threads,), (cu(x), cu(y), np.int32(n)))
sync()
check(y, torch.relu(x))
''')
solution('''
# kernel body:
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = fmaxf(x[i], 0.0f);

# host:
blocks = (n + threads - 1) // threads   # ceil-div
''', "Why `if (i < n)`? The last block has 256 threads but only a few elements left. Without the check, those threads "
     "write past the end of the array, and the GPU often won't crash: it silently corrupts memory. "
     "(`compute-sanitizer` catches this, see the Tools section.)")

md("""
#### 🛠 Exercise 7.2: Fusion by hand
Lesson 02 measured `((x * 2) + 1).relu()` in PyTorch: 3 kernels, 6 trips to memory.
Write it as **one** kernel and measure the speedup. Predict it first.
""")
code('''
fused_src = r"""
extern "C" __global__
void fused(const float* x, float* y, int n) {
    // TODO: y[i] = max(2*x[i] + 1, 0) with index + bounds check
}
"""
fused = compile_kernel(fused_src, "fused")

n = 1 << 24
x = torch.randn(n, device=dev)
y = torch.empty_like(x)
run = lambda: fused(((n + 255) // 256,), (256,), (cu(x), cu(y), np.int32(n)))
run(); sync()
if check(y, ((x * 2) + 1).relu()):
    t_torch, t_mine = benchmark(lambda: ((x * 2) + 1).relu()), benchmark(run)
    print(f"torch (3 kernels): {t_torch:.3f} ms   yours (1 kernel): {t_mine:.3f} ms   speedup {t_torch / t_mine:.1f}x")
    print(f"your bandwidth: {gbps(2 * n * 4, t_mine):.0f} GB/s (of {T4_PEAK_GBPS})")
''')
solution('''
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = fmaxf(2.0f * x[i] + 1.0f, 0.0f);
''', "~3x faster: 2 memory passes instead of 6. This is *exactly* what `torch.compile` does for you.")

md("""
#### 🛠 Exercise 7.3: Matrix transpose: coalescing, shared memory and bank conflicts
A transpose does zero math, so it's pure memory movement. The naive version reads rows (coalesced) but
writes columns (scattered). The fix: load a 32×32 tile into **shared memory**, then write it out row-wise.

Fill in the **write phase** of `transpose_tiled`. Then the cell compares `PAD=0` vs `PAD=1`.
""")
code('''
transpose_src = r"""
#define TILE 32
extern "C" __global__
void transpose_naive(const float* in, float* out, int rows, int cols) {
    int c = blockIdx.x * TILE + threadIdx.x;
    int r = blockIdx.y * TILE + threadIdx.y;
    if (r < rows && c < cols) out[c * rows + r] = in[r * cols + c];  // write is strided by `rows`!
}

extern "C" __global__
void transpose_tiled(const float* in, float* out, int rows, int cols) {
    __shared__ float tile[TILE][TILE + PAD];
    // read phase: coalesced read of one 32x32 input tile
    int c = blockIdx.x * TILE + threadIdx.x;
    int r = blockIdx.y * TILE + threadIdx.y;
    if (r < rows && c < cols) tile[threadIdx.y][threadIdx.x] = in[r * cols + c];
    __syncthreads();

    // write phase: this block's tile lands at block (blockIdx.y, blockIdx.x) of the output.
    // TODO: compute the output row `orow` and column `ocol` for this thread so that
    //       neighbouring threadIdx.x write NEIGHBOURING addresses, then
    //       out[orow * rows + ocol] = tile[?][?];   (output has `cols` rows and `rows` columns)
}
"""

rows, cols = 8192, 4096
x = torch.randn(rows, cols, device=dev)
grid, block = ((cols + 31) // 32, (rows + 31) // 32), (32, 32)
for pad in [0, 1]:
    k = compile_kernel(transpose_src, "transpose_tiled", options=(f"-DPAD={pad}",))
    out = torch.zeros(cols, rows, device=dev)
    k(grid, block, (cu(x), cu(out), np.int32(rows), np.int32(cols))); sync()
    print(f"tiled PAD={pad}:", end=" ")
    if check(out, x.t()):
        ms = benchmark(lambda: k(grid, block, (cu(x), cu(out), np.int32(rows), np.int32(cols))))
        print(f"   {ms:.3f} ms  {gbps(2 * x.numel() * 4, ms):.0f} GB/s")

naive = compile_kernel(transpose_src, "transpose_naive", options=("-DPAD=0",))
out = torch.empty(cols, rows, device=dev)
ms = benchmark(lambda: naive(grid, block, (cu(x), cu(out), np.int32(rows), np.int32(cols))))
print(f"naive:        {ms:.3f} ms  {gbps(2 * x.numel() * 4, ms):.0f} GB/s")
print(f"torch .t().contiguous(): {benchmark(lambda: x.t().contiguous()):.3f} ms")
''')
solution('''
    int ocol = blockIdx.y * TILE + threadIdx.x;   // output column = input row
    int orow = blockIdx.x * TILE + threadIdx.y;   // output row    = input column
    if (orow < cols && ocol < rows) out[orow * rows + ocol] = tile[threadIdx.x][threadIdx.y];
''', "**Why PAD=1 is faster:** shared memory has 32 *banks*. Reading `tile[threadIdx.x][threadIdx.y]` means a warp reads "
     "a *column* of the tile; with width 32 every element of that column sits in the **same bank**, so 32 accesses are "
     "serialised (a 32-way *bank conflict*). Padding the width to 33 shifts each row by one bank, so the column spreads "
     "across all 32 banks.")

md("""
#### 🛠 Exercise 7.4: Matmul tile size experiment
The tiled matmul from `matmul.cu`, with `TILE` as a compile-time option. **Predict** which of 8 / 16 / 32 is fastest.
""")
code('''
matmul_src = r"""
extern "C" __global__
void matmul_tiled(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty, col = blockIdx.x * TILE + tx;
    float acc = 0.f;
    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        As[ty][tx] = (row < M && t * TILE + tx < K) ? A[row * K + t * TILE + tx] : 0.f;
        Bs[ty][tx] = (t * TILE + ty < K && col < N) ? B[(t * TILE + ty) * N + col] : 0.f;
        __syncthreads();
        for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = acc;
}
"""
N = 2048
A, B = torch.randn(N, N, device=dev), torch.randn(N, N, device=dev)
C = torch.empty(N, N, device=dev)
for tile in [8, 16, 32]:
    k = compile_kernel(matmul_src, "matmul_tiled", options=(f"-DTILE={tile}",))
    grid, block = ((N + tile - 1) // tile, (N + tile - 1) // tile), (tile, tile)
    launch = lambda: k(grid, block, (cu(A), cu(B), cu(C), np.int32(N), np.int32(N), np.int32(N)))
    launch(); sync()
    assert torch.allclose(C, A @ B, rtol=1e-3, atol=1e-2)
    ms = benchmark(launch, iters=10)
    print(f"TILE={tile:2d}  {ms:7.3f} ms  {2 * N**3 / ms / 1e9:5.2f} TFLOP/s")
print(f"cuBLAS   {benchmark(lambda: A @ B, iters=10):7.3f} ms")
# TODO (think): each loaded element is reused TILE times. Why isn't bigger always better?
''')
md("""
<details><summary>💡 <b>Answer</b></summary>

Bigger tiles mean more reuse per global load (less memory traffic), **but** also more shared memory and threads per block,
so fewer blocks fit on each SM at once (*occupancy*), and each thread still does only one output.
The real jump comes from **register tiling**: each thread computes e.g. a 4×4 or 8×8 block of `C`, reusing values
held in registers (faster than shared memory). That's how you approach cuBLAS.
Great next step: Simon Boehm's "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance".
</details>
""")

md("""
#### 🛠 Exercise 7.5 (challenge): Row sums with one warp per row
Sum each row of a `[rows, 1024]` matrix. Use **one warp (32 threads) per row**: each lane sums a strided
slice, then combine the 32 partial sums with `__shfl_down_sync` (see `warp_reduce_sum` in `reduction.cu`).
""")
code('''
rowsum_src = r"""
extern "C" __global__
void rowsum(const float* x, float* out, int rows, int cols) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;  // which row this warp handles
    int lane = threadIdx.x % 32;
    if (row >= rows) return;
    float v = 0.f;
    // TODO 1: lane sums x[row*cols + c] for c = lane, lane+32, lane+64, ...
    // TODO 2: warp reduction with __shfl_down_sync(0xffffffff, v, offset), offset = 16, 8, 4, 2, 1
    // TODO 3: lane 0 writes out[row]
}
"""
rowsum = compile_kernel(rowsum_src, "rowsum")
rows, cols = 16384, 1024
x = torch.randn(rows, cols, device=dev)
out = torch.zeros(rows, device=dev)
warps_per_block = 8
launch = lambda: rowsum(((rows + warps_per_block - 1) // warps_per_block,), (32 * warps_per_block,),
                        (cu(x), cu(out), np.int32(rows), np.int32(cols)))
launch(); sync()
if check(out, x.sum(1), atol=1e-3):
    print(f"yours {benchmark(launch):.3f} ms   torch {benchmark(lambda: x.sum(1)):.3f} ms")
''')
solution('''
    for (int c = lane; c < cols; c += 32) v += x[row * cols + c];   // coalesced: lanes read neighbours
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffff, v, offset);
    if (lane == 0) out[row] = v;
''', "Note the loop order: in each iteration the 32 lanes read 32 *consecutive* floats, which is coalesced. "
     "If instead each lane summed its own contiguous chunk, every load would be scattered.")

# =============================================================================
start("08_cuda_simulator")
md("""
# Lesson 08: The CUDA programming model, in Python (Numba)

**🎯 Goal:** see threads, blocks, shared memory and races through Numba, first in the CPU simulator, then on the real GPU.

**📖 Read:** `lessons/08_cuda_simulator.py`
""")
code("!python lessons/08_cuda_simulator.py")
md("Same kernels on the real GPU:")
code("!NUMBA_ENABLE_CUDASIM=0 python lessons/08_cuda_simulator.py")
md("""
#### 🛠 Exercise 8.1: See a race condition on real hardware
**🤔 Predict:** 1,048,576 threads each do `counter[0] += 1`. What's the final count?
(If Numba errors on import, run `!pip install -q numba-cuda[cu12]` and restart.)
""")
code('''
from numba import cuda

@cuda.jit
def racy(counter):
    counter[0] += 1                       # read, add, write: three separate steps

@cuda.jit
def safe(counter):
    cuda.atomic.add(counter, 0, 1)        # one indivisible hardware operation

for k in (racy, safe):
    c = cuda.to_device(np.zeros(1, np.int32))
    k[4096, 256](c)
    print(f"{k.__name__:5s} -> {c.copy_to_host()[0]:>9,}   (expected {4096 * 256:,})")
''')
md("""
#### 🛠 Exercise 8.2: Histogram with atomics
""")
code('''
@cuda.jit
def histogram(data, bins):
    i = cuda.grid(1)
    # TODO: if i is in range, increment bins[data[i]] safely

data = np.random.randint(0, 16, 1_000_000).astype(np.int32)
bins = cuda.to_device(np.zeros(16, np.int32))
histogram[(data.size + 255) // 256, 256](cuda.to_device(data), bins)
got, want = bins.copy_to_host(), np.bincount(data, minlength=16)
print("✅ correct" if (got == want).all() else f"❌ got {got}\\n   want {want}")
''')
solution('''
    if i < data.shape[0]:
        cuda.atomic.add(bins, data[i], 1)
''', "Challenge: with only 16 bins, all threads collide on 16 addresses. Faster: each block builds a private histogram "
     "in **shared memory** (`cuda.shared.array(16, np.int32)`), then adds it to the global one once per block.")

# =============================================================================
start("09_streams_and_graphs")
md("""
# Lesson 09: Streams and CUDA graphs

**🎯 Goal:** overlap copies with compute using streams; remove launch overhead with CUDA graphs.

**📖 Read:** `lessons/09_streams_and_graphs.py`

**🤔 Predict:** 400 tiny kernels launched one by one vs replayed as a graph: how much faster? (Recall Exercise 1.2.)
""")
code("!python lessons/09_streams_and_graphs.py")
md("""
**✅ What you should see:** the graph replay is many times faster: one launch instead of 400. Overlap gains depend
on the relative size of the copy and the matmul.
""")
md("""
#### 🛠 Exercise 9.1: CUDA graphs the easy way
`torch.compile(mode="reduce-overhead")` captures CUDA graphs for you. Test it on a small model with batch size 1,
where launch overhead dominates.
""")
code('''
model = torch.nn.Sequential(*[torch.nn.Linear(256, 256) for _ in range(20)]).to(dev).eval()
inp = torch.randn(1, 256, device=dev)

fast = None  # TODO: torch.compile the model with mode="reduce-overhead"
if fast is not None:
    with torch.no_grad():
        for _ in range(3):
            fast(inp)  # warmup + graph capture
        print(f"eager:           {benchmark(lambda: model(inp)):.3f} ms")
        print(f"reduce-overhead: {benchmark(lambda: fast(inp)):.3f} ms")
''')
solution('fast = torch.compile(model, mode="reduce-overhead")',
         "20 layers × ~2 kernels = ~40 launches of tiny work: almost all overhead. Graphs make it one launch.")
md("""
**➡️ Next:** `09b_synchronization.ipynb`: step-by-step practice with events, streams, `non_blocking` races and
multithreaded producers/consumers.
""")

# =============================================================================
start("09b_synchronization")
md("""
# Lesson 09b: Synchronization practice (events, streams, threads)

**🎯 Goal:** get comfortable with *who waits for whom*. Seven small steps, each building on the last.
This is the advanced part of GPU programming. Take it slowly, and feel free to come back to it after lesson 10.

**The 3 rules you'll practise:**
1. GPU work is **queued**: the CPU moves on before the GPU finishes.
2. An **event** is a bookmark placed in a stream's queue; the GPU marks it complete when it gets there.
3. Two layers of sync: **GPU layer** (CUDA events/streams: "is the data computed?") and
   **CPU layer** (Python `threading`: "has the other thread done its part yet?").

Every exercise is built so the bug shows up **every time**: we queue long GPU work first (`busy()`),
so a missing sync always gives a ❌.
""")
md("### Helpers for this notebook")
code('''
import queue, threading, time

A = torch.randn(4096, 4096, device=dev)
torch.cuda.synchronize()

def busy(n=10):
    """Queue n big matmuls on the CURRENT stream (~15-20 ms each on a T4). Keeps the GPU busy."""
    for _ in range(n):
        torch.mm(A, A)

def ok(cond, good="✅ correct", bad="❌ not yet"):
    print(good if cond else bad)
    return cond

t0 = time.perf_counter(); busy(10); torch.cuda.synchronize()
print(f"busy(10) takes ~{(time.perf_counter() - t0) * 1e3:.0f} ms of GPU time")
''')

# ---- 1
md("""
---
## Step 1: An event is a bookmark the GPU reaches *later*

**🤔 Predict:** right after `e.record()`, is `e.query()` True or False? And after `e.synchronize()`?

- `e.record()` places a bookmark at the end of the current stream's queue (it doesn't mark it done!)
- `e.query()` asks "has the GPU reached it?" and never waits
- `e.synchronize()` makes the CPU wait until the GPU reaches it
""")
code('''
e = torch.cuda.Event()
busy(10)                     # ~150 ms of work queued; the CPU continues immediately
# TODO 1: record e on the current stream (after the busy work)
reached_now = e.query()
# TODO 2: make the CPU wait until the GPU reaches e
reached_later = e.query()

print(f"right after record: {reached_now}   after synchronize: {reached_later}")
ok(reached_now is False and reached_later is True,
   bad="❌ expected False then True. (Note: an event that was never recorded reports True!)")
''')
solution('''
e.record()
reached_now = e.query()      # False: GPU is still doing the matmuls
e.synchronize()
reached_later = e.query()    # True
''', "If you skip `e.record()`, `query()` says **True** immediately: an unrecorded event counts as complete. "
     "Remember this one; it comes back in Step 7.")

# ---- 2
md("""
---
## Step 2: An event marks a **stream**, not an operation

The busy work runs on a side stream `s1`, but the event is recorded on the wrong stream.

**🤔 Predict:** what does `e.query()` say right after recording? Is it telling the truth about `s1`'s work?
""")
code('''
s1 = torch.cuda.Stream()
e = torch.cuda.Event()
torch.cuda.synchronize()

with torch.cuda.stream(s1):
    busy(10)                 # ~150 ms of work on s1
e.record()                   # TODO: BUG - this bookmarks the DEFAULT stream (idle!). Bookmark s1 instead.

reached = e.query()
print(f"right after record: e.query() = {reached}")
ok(reached is False, good="✅ correct: the event now waits for s1's work",
   bad="❌ the event says 'done' although s1 is still busy: it's on the wrong stream")
torch.cuda.synchronize()
''')
solution('''
e.record(s1)                 # or: call e.record() INSIDE the `with torch.cuda.stream(s1):` block
''', "`record()` with no argument uses the thread's *current* stream. Outside the `with` block that's the default "
     "stream, which has nothing queued, so the bookmark is reached instantly.")

# ---- 3
md("""
---
## Step 3: The `non_blocking` race (CPU overwrites the source too early)

`src.to(dev, non_blocking=True)` only *queues* the copy. Here the copy waits in line behind `busy()`,
so when the CPU overwrites `src`, the GPU hasn't read it yet.

**🤔 Predict:** `src` was all zeros when we "copied" it. What will `y.mean()` be?
""")
code('''
src = torch.zeros(4 * 2**20).pin_memory()     # 16 MB of zeros, pinned (needed for a truly async copy)
torch.cuda.synchronize()

busy(10)                                      # the copy below waits behind this work
y = src.to(dev, non_blocking=True)            # returns immediately; the copy hasn't happened yet
# TODO: make sure the copy has finished before the CPU writes to src.
#       Use an event (record it right after the copy, then wait on it).
src.fill_(1.0)                                # CPU overwrites the source

torch.cuda.synchronize()
print(f"y.mean() = {y.mean().item()}   (should be 0.0: we copied zeros)")
ok(y.mean().item() == 0.0, bad="❌ the GPU copied the NEW values: the CPU wrote to src before the copy ran")
''')
solution('''
y = src.to(dev, non_blocking=True)
copy_done = torch.cuda.Event()
copy_done.record()            # bookmark right after the copy, same (current) stream
copy_done.synchronize()       # CPU waits for the copy only
src.fill_(1.0)                # safe now
''', "In real code you'd do useful CPU work between `record()` and `synchronize()`, which is the whole point of `non_blocking`. "
     "`torch.cuda.synchronize()` would also work, but it waits for *all* GPU work.")

# ---- 4
md("""
---
## Step 4: Cross-stream dependency, a GPU-side wait

A producer stream `s1` computes `y` (slowly). The default stream then sums it. Streams don't wait for each other
automatically. Make the default stream wait for `y_ready` **without blocking the CPU**.

**🤔 Predict:** without a wait, what does `y.sum()` return: `n`, `0`, or something in between?
""")
code('''
n = 1 << 20
s1 = torch.cuda.Stream()
y = torch.zeros(n, device=dev)
torch.cuda.synchronize()

with torch.cuda.stream(s1):
    busy(10)
    y.fill_(1.0)                              # y becomes all ones, but only after the busy work
    y_ready = torch.cuda.Event()
    y_ready.record(s1)

t0 = time.perf_counter()
# TODO: make the DEFAULT stream wait for y_ready (GPU-side, the CPU must not block)
total = y.sum()                               # queued on the default stream
cpu_ms = (time.perf_counter() - t0) * 1e3

print(f"sum = {total.item():,.0f} (expected {n:,})   CPU was blocked for {cpu_ms:.1f} ms")
ok(total.item() == n, bad="❌ the sum ran before s1 finished filling y")
ok(cpu_ms < 20, good="✅ CPU didn't block", bad="❌ the CPU waited: use a GPU-side wait, not synchronize()")
''')
solution('''
torch.cuda.current_stream().wait_event(y_ready)   # or: torch.cuda.current_stream().wait_stream(s1)
''', "`wait_event` puts a 'wait here' instruction into the default stream's queue. The CPU continues immediately; the GPU "
     "holds back the sum until `s1` reaches `y_ready`. `.item()` at the end is where the CPU finally waits.")

# ---- 5
md("""
---
## Step 5: Quiz, the memory-allocator trap (`record_stream`)

No code, just think it through:

```python
with torch.cuda.stream(s1):
    y = torch.randn(n, device=dev)      # y's memory is allocated "on s1"
s2.wait_stream(s1)
with torch.cuda.stream(s2):
    z = long_kernel(y)                  # s2 reads y for a long time...
del y                                   # ...but we drop our reference right away
with torch.cuda.stream(s1):
    w = torch.empty(n, device=dev)      # ??? 
    w.fill_(0)
```

**🤔 Question:** PyTorch's caching allocator tracks memory per stream. After `del y`, it thinks y's memory is free
*for s1*. What can happen to `w`, and how does `y.record_stream(s2)` (called before `del y`) fix it?
""")
md("""
<details><summary>💡 <b>Answer</b></summary>

`w` may get **the same memory** `y` had, because the allocator only waits for *s1's* work before reusing it.
Then `w.fill_(0)` on s1 overwrites the data while s2's `long_kernel` is still reading it, giving silently wrong `z`.

`y.record_stream(s2)` tells the allocator: "this memory is also used on s2; don't hand it out again until s2's
queued work (at the time of freeing) is done". You need it whenever a tensor allocated on one stream is used on another.
</details>
""")

# ---- 6
md("""
---
## Step 6: Two threads, a producer and a consumer (both layers together)

- **CPU layer:** a `queue.Queue` hands `(i, y, ready_event)` from the producer thread to the consumer thread.
- **GPU layer:** the consumer's stream waits on `ready_event` before reading `y`.

Fill in the 3 TODOs. The producer is slowed down by `busy()`, so missing a wait gives wrong sums.
""")
code('''
N_ITEMS, n = 4, 1 << 20
q = queue.Queue()
results = {}

def producer():
    s = torch.cuda.Stream()
    for i in range(N_ITEMS):
        with torch.cuda.stream(s):
            y = torch.zeros(n, device=dev)
            busy(3)                           # slow producer
            y.fill_(i + 1.0)                  # item i should sum to (i+1) * n
            ready = None                      # TODO 1: create an event and record it on s
        q.put((i, y, ready))                  # CPU layer: hand over tensor + bookmark
    q.put(None)                               # "no more items"

def consumer():
    s = torch.cuda.Stream()
    while (item := q.get()) is not None:      # CPU layer: wait for the next item
        i, y, ready = item
        with torch.cuda.stream(s):
            # TODO 2: make stream s wait for `ready` (GPU layer)
            # TODO 3: tell the allocator that y is also used on stream s
            results[i] = y.sum()
        s.synchronize()

tp, tc = threading.Thread(target=producer), threading.Thread(target=consumer)
tp.start(); tc.start(); tp.join(); tc.join()

got = {i: results[i].item() for i in sorted(results)}
print("sums:", got)
ok(all(got.get(i) == (i + 1) * n for i in range(N_ITEMS)), bad="❌ some sums were computed before y was ready")
''')
solution('''
# TODO 1 (producer):
            ready = torch.cuda.Event()
            ready.record(s)
# TODO 2 + 3 (consumer):
            s.wait_event(ready)
            y.record_stream(s)
''', "The queue guarantees the consumer only sees `ready` **after** it was recorded (CPU layer). "
     "`wait_event` guarantees the sum runs after the fill finished (GPU layer). `record_stream` keeps the allocator "
     "from reusing `y`'s memory while the consumer still reads it (Step 5).")

# ---- 7
md("""
---
## Step 7: Bug hunt, waiting on an event nobody has recorded yet

The consumer waits on a shared event, but the producer starts late. Remember Step 1: an **unrecorded** event
counts as complete, so `synchronize()` returns immediately.

Fix it with a **CPU-side** signal (`threading.Event`): the producer sets it after recording, and the consumer waits for it first.
""")
code('''
n = 1 << 20
shared = {"event": torch.cuda.Event(), "y": None}
recorded = threading.Event()                  # CPU-layer signal (a Python threading.Event, not a CUDA event!)
out = {}

def producer():
    time.sleep(0.2)                           # slow to start (loading data, etc.)
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        y = torch.zeros(n, device=dev)
        busy(5)
        y.fill_(7.0)
        shared["y"] = y
        shared["event"].record(s)
    # TODO 2: tell the consumer the CUDA event is now recorded

def consumer():
    # TODO 1: wait (CPU-side) until the producer has recorded the CUDA event
    shared["event"].synchronize()             # GPU layer: wait for the fill to finish
    y = shared["y"]
    out["value"] = None if y is None else y.sum().item()

tp, tc = threading.Thread(target=producer), threading.Thread(target=consumer)
tc.start(); tp.start(); tp.join(); tc.join()

print("consumer saw:", out["value"], f"(expected {7 * n:,})")
ok(out["value"] == 7 * n, bad="❌ the consumer didn't wait: the event wasn't recorded yet, so synchronize() returned at once")
''')
solution('''
# TODO 2 (producer, after record):
    recorded.set()
# TODO 1 (consumer, first line):
    recorded.wait()
''', "Order is always: **CPU handoff first** (`recorded.wait()`: 'the bookmark exists'), **then the GPU wait** "
     "(`event.synchronize()`: 'the GPU reached it'). In Step 6 the `Queue` played the role of `recorded`.")

md("""
---
## Cheat sheet

| I want… | Use |
|---|---|
| CPU waits for *everything* on the GPU | `torch.cuda.synchronize()` (simple, but blunt) |
| CPU waits for one point in one stream | `e = torch.cuda.Event(); e.record(s); … e.synchronize()` |
| Check without waiting | `e.query()` |
| Stream B waits for stream A (CPU keeps going) | `B.wait_event(e)` or `B.wait_stream(A)` |
| A tensor from stream A is used on stream B | the above **plus** `t.record_stream(B)` |
| Thread B knows thread A has *recorded* the event | `queue.Queue` / `threading.Event` |
| Reuse a pinned CPU buffer after `non_blocking` copy | wait on an event recorded after the copy |
""")

# =============================================================================
start("10_triton")
md("""
# Lesson 10: Triton: GPU kernels in Python

**🎯 Goal:** write kernels at the *block* level. Triton handles coalescing and shared memory for you.
Compare to how much code the CUDA versions needed.

**📖 Read:** `lessons/10_triton.py`
""")
code("!python lessons/10_triton.py")
md("""
#### 🛠 Exercise 10.1: The fused kernel from 7.2, in Triton
Each *program* handles a block of `BLOCK` elements at once.
""")
code('''
import triton
import triton.language as tl

@triton.jit
def fused_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, 1)  # TODO: should cover BLOCK elements, not 1
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = x                                  # TODO: relu(2x + 1) -- see tl.maximum
    tl.store(y_ptr + offs, y, mask=mask)

n = 1 << 24
x = torch.randn(n, device=dev)
y = torch.zeros_like(x)
launch = lambda: fused_kernel[(triton.cdiv(n, 1024),)](x, y, n, BLOCK=1024)
launch(); sync()
if check(y, ((x * 2) + 1).relu()):
    print(f"triton {benchmark(launch):.3f} ms   torch unfused {benchmark(lambda: ((x * 2) + 1).relu()):.3f} ms")
''')
solution('''
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    y = tl.maximum(2 * x + 1, 0.0)
''', "Same speed as your CUDA version from 7.2, but you never wrote a thread index or bounds check per thread. "
     "Triton works on whole blocks, and `mask` replaces `if (i < n)`.")

# =============================================================================
start("11_debugging_tools")
md("""
# Lesson 11: Debugging and profiling tools

**🎯 Goal:** catch silent memory bugs and read hardware metrics.


**compute-sanitizer** finds out-of-bounds accesses and races. Below, a kernel that forgets its bounds check:
""")
code(r'''
%%writefile /content/oob.cu
#include <cstdio>
__global__ void add_one(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] += 1.0f;  // BUG: no `if (i < n)`
}
int main() {
    int n = 1000;
    float* x;
    cudaMalloc(&x, n * sizeof(float));
    add_one<<<(n + 255) / 256, 256>>>(x, n);   // 1024 threads for 1000 elements
    cudaDeviceSynchronize();
    printf("finished: %s\n", cudaGetErrorString(cudaGetLastError()));
    cudaFree(x);
}
''')
code("!nvcc -arch=native /content/oob.cu -o /content/oob && /content/oob\n"
     "!compute-sanitizer /content/oob 2>&1 | head -20")
md("""
Notice: the program alone usually prints `no error`. The bug is **silent**. compute-sanitizer reports
`Invalid __global__ read/write` with the thread and block that did it. Fix the kernel and rerun to see it go clean.

**Nsight Compute (`ncu`)** gives per-kernel hardware metrics. Cloud VMs often block GPU counters: if you see
`ERR_NVGPUCTRPERM`, it's unavailable here.
""")
code("!ncu --section SpeedOfLight /content/oob 2>&1 | tail -25")

md("""
---
## Where next?
- **Matmul challenge:** add register tiling to Exercise 7.4 (each thread computes 4×4 outputs). Target: >50% of cuBLAS.
- **Online softmax:** compute max and sum in *one* pass (the core trick of FlashAttention).
- **Edit the project kernels:** change `cudalab/kernels/*.cu`, then `!pytest -q` and `!python lessons/07_custom_kernels.py`.
- **Save your work:** the runtime is temporary. Copy solutions you're proud of back to your Mac / repo.
""")

save()
old = OUT / "colab_cuda.ipynb"
if old.exists():
    old.unlink()
print("wrote", len(written), "notebooks:", ", ".join(written))
if skipped:
    print("SKIPPED (you have local edits; use --force to overwrite):", ", ".join(skipped))
