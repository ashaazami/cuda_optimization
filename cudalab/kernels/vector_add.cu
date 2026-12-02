// Lesson 06a: the "hello world" of CUDA.
// Concepts: grid / block / thread indexing, bounds checks, launching on PyTorch's stream.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

// __global__ = runs on the GPU, called from the CPU. One thread handles one element.
__global__ void vector_add_kernel(const float* __restrict__ a,
                                  const float* __restrict__ b,
                                  float* __restrict__ out,
                                  int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;  // global thread id
    if (i < n) {                                                // last block may overhang
        out[i] = a[i] + b[i];
    }
}

// Grid-stride loop: a fixed-size grid walks over any n. Fewer blocks, more work per thread.
__global__ void vector_add_grid_stride_kernel(const float* __restrict__ a,
                                              const float* __restrict__ b,
                                              float* __restrict__ out,
                                              int64_t n) {
    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        out[i] = a[i] + b[i];
    }
}

static void check_inputs(const torch::Tensor& a, const torch::Tensor& b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(a.scalar_type() == torch::kFloat32 && b.scalar_type() == torch::kFloat32, "float32 only");
    TORCH_CHECK(a.sizes() == b.sizes(), "shape mismatch");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "inputs must be contiguous");
}

torch::Tensor vector_add(torch::Tensor a, torch::Tensor b, int64_t threads_per_block) {
    check_inputs(a, b);
    auto out = torch::empty_like(a);
    int64_t n = a.numel();
    int threads = (int)threads_per_block;
    int64_t blocks = (n + threads - 1) / threads;  // ceil-div
    // Launch on PyTorch's current stream so ordering with other torch ops is preserved.
    vector_add_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor vector_add_grid_stride(torch::Tensor a, torch::Tensor b) {
    check_inputs(a, b);
    auto out = torch::empty_like(a);
    int64_t n = a.numel();
    int threads = 256;
    int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    int64_t blocks = std::min<int64_t>((n + threads - 1) / threads, (int64_t)sms * 32);
    vector_add_grid_stride_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("vector_add", &vector_add, "a + b", py::arg("a"), py::arg("b"), py::arg("threads_per_block") = 256);
    m.def("vector_add_grid_stride", &vector_add_grid_stride, "a + b (grid-stride loop)");
}
