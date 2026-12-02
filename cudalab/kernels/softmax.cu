// Lesson 06d: row-wise softmax for a [rows, cols] matrix. One block per row.
// Concepts: block-level reductions (max, then sum), numerical stability (subtract the max),
// and kernel fusion - the whole softmax is ONE kernel instead of several torch ops.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// Reduce across the whole block: warp-reduce, stash per-warp results in shared mem, reduce again.
__device__ float block_max(float v) {
    __shared__ float sh[32];
    int lane = threadIdx.x % 32, wid = threadIdx.x / 32, nwarps = (blockDim.x + 31) / 32;
    v = warp_max(v);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    if (wid == 0) {
        v = (lane < nwarps) ? sh[lane] : -INFINITY;
        v = warp_max(v);
        if (lane == 0) sh[0] = v;
    }
    __syncthreads();
    float r = sh[0];
    __syncthreads();  // so sh can be safely reused by a later call
    return r;
}
__device__ float block_sum(float v) {
    __shared__ float sh[32];
    int lane = threadIdx.x % 32, wid = threadIdx.x / 32, nwarps = (blockDim.x + 31) / 32;
    v = warp_sum(v);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    if (wid == 0) {
        v = (lane < nwarps) ? sh[lane] : 0.f;
        v = warp_sum(v);
        if (lane == 0) sh[0] = v;
    }
    __syncthreads();
    float r = sh[0];
    __syncthreads();
    return r;
}

__global__ void softmax_kernel(const float* __restrict__ x, float* __restrict__ y, int cols) {
    const float* row_in = x + (int64_t)blockIdx.x * cols;
    float* row_out = y + (int64_t)blockIdx.x * cols;

    float m = -INFINITY;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, row_in[c]);
    m = block_max(m);

    float s = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += __expf(row_in[c] - m);
    s = block_sum(s);

    float inv = 1.f / s;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) row_out[c] = __expf(row_in[c] - m) * inv;
}

torch::Tensor softmax(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == torch::kFloat32, "2D float32 CUDA tensor");
    x = x.contiguous();
    auto y = torch::empty_like(x);
    int rows = x.size(0), cols = x.size(1);
    int threads = cols >= 1024 ? 1024 : ((cols + 31) / 32) * 32;  // multiple of a warp
    softmax_kernel<<<rows, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), cols);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("softmax", &softmax); }
