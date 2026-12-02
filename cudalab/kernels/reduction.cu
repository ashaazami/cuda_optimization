// Lesson 06c: sum of a vector, three ways.
//   1. atomic : every thread atomicAdd()s into one float -> massive contention, serialised
//   2. shared : tree reduction in shared memory per block, one atomic per block
//   3. warp   : grid-stride accumulation + warp shuffles (__shfl_down_sync), no shared-mem tree
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

__global__ void sum_atomic_kernel(const float* x, float* out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(out, x[i]);
}

__global__ void sum_shared_kernel(const float* x, float* out, int64_t n) {
    extern __shared__ float s[];  // size set at launch (3rd <<<>>> arg)
    int tid = threadIdx.x;
    // Each thread adds two elements while loading -> half as many blocks needed.
    int64_t i = (int64_t)blockIdx.x * blockDim.x * 2 + tid;
    float v = 0.f;
    if (i < n) v += x[i];
    if (i + blockDim.x < n) v += x[i + blockDim.x];
    s[tid] = v;
    __syncthreads();
    // Sequential addressing: active threads stay contiguous -> no warp divergence, no bank conflicts.
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out, s[0]);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    // Threads in a warp exchange registers directly - no shared memory needed.
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}

__global__ void sum_warp_kernel(const float* __restrict__ x, float* out, int64_t n) {
    float v = 0.f;
    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) v += x[i];

    v = warp_reduce_sum(v);
    __shared__ float warp_sums[32];
    int lane = threadIdx.x % 32, wid = threadIdx.x / 32;
    if (lane == 0) warp_sums[wid] = v;
    __syncthreads();
    if (wid == 0) {
        v = (threadIdx.x < blockDim.x / 32) ? warp_sums[lane] : 0.f;
        v = warp_reduce_sum(v);
        if (lane == 0) atomicAdd(out, v);
    }
}

static void check(const torch::Tensor& x) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kFloat32,
                "contiguous float32 CUDA tensor required");
}

torch::Tensor sum_atomic(torch::Tensor x) {
    check(x);
    auto out = torch::zeros({}, x.options());
    int64_t n = x.numel();
    int threads = 256;
    sum_atomic_kernel<<<(n + threads - 1) / threads, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor sum_shared(torch::Tensor x) {
    check(x);
    auto out = torch::zeros({}, x.options());
    int64_t n = x.numel();
    int threads = 256;
    int64_t blocks = (n + threads * 2 - 1) / (threads * 2);
    sum_shared_kernel<<<blocks, threads, threads * sizeof(float), at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor sum_warp(torch::Tensor x) {
    check(x);
    auto out = torch::zeros({}, x.options());
    int64_t n = x.numel();
    int threads = 256;
    int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    int64_t blocks = std::max<int64_t>(1, std::min<int64_t>((n + threads - 1) / threads, (int64_t)sms * 8));
    sum_warp_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sum_atomic", &sum_atomic);
    m.def("sum_shared", &sum_shared);
    m.def("sum_warp", &sum_warp);
}
