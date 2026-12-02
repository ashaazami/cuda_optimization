// Lesson 06b: matrix multiply C[M,N] = A[M,K] @ B[K,N], three versions.
//   1. uncoalesced : threadIdx.x walks rows -> neighbouring threads hit addresses K floats apart
//   2. naive       : threadIdx.x walks cols -> neighbouring threads read neighbouring addresses (coalesced)
//   3. tiled       : blocks cooperatively stage TILE x TILE tiles in shared memory, reusing each
//                    global load TILE times. This is the classic first real optimization.
// Compare all three against torch.matmul (cuBLAS) to see how far there still is to go.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

constexpr int TILE = 32;

__global__ void matmul_uncoalesced_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;  // BAD: x is the fastest-varying thread index
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float acc = 0.f;
        for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
        C[row * N + col] = acc;
    }
}

__global__ void matmul_naive_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;  // GOOD: a warp reads a contiguous row of B / writes C
    if (row < M && col < N) {
        float acc = 0.f;
        for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
        C[row * N + col] = acc;
    }
}

__global__ void matmul_tiled_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                    float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[TILE][TILE];  // shared memory: on-chip, ~100x faster than global
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;
    float acc = 0.f;

    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        int a_col = t * TILE + tx;
        int b_row = t * TILE + ty;
        // Each thread loads ONE element of each tile (zero-pad at the edges).
        As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.f;
        Bs[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.f;
        __syncthreads();  // wait until the whole tile is loaded

        #pragma unroll
        for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();  // wait before anyone overwrites the tile
    }
    if (row < M && col < N) C[row * N + col] = acc;
}

enum class Variant { Uncoalesced, Naive, Tiled };

static torch::Tensor run(torch::Tensor A, torch::Tensor B, Variant v) {
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "CUDA tensors required");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2 && A.size(1) == B.size(0), "bad shapes");
    TORCH_CHECK(A.scalar_type() == torch::kFloat32 && B.scalar_type() == torch::kFloat32, "float32 only");
    A = A.contiguous();
    B = B.contiguous();
    int M = A.size(0), K = A.size(1), N = B.size(1);
    auto C = torch::empty({M, N}, A.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 block(TILE, TILE);  // 1024 threads

    const float *a = A.data_ptr<float>(), *b = B.data_ptr<float>();
    float* c = C.data_ptr<float>();
    switch (v) {
        case Variant::Uncoalesced: {
            dim3 grid((M + TILE - 1) / TILE, (N + TILE - 1) / TILE);
            matmul_uncoalesced_kernel<<<grid, block, 0, stream>>>(a, b, c, M, N, K);
            break;
        }
        case Variant::Naive: {
            dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
            matmul_naive_kernel<<<grid, block, 0, stream>>>(a, b, c, M, N, K);
            break;
        }
        case Variant::Tiled: {
            dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
            matmul_tiled_kernel<<<grid, block, 0, stream>>>(a, b, c, M, N, K);
            break;
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}

torch::Tensor matmul_uncoalesced(torch::Tensor A, torch::Tensor B) { return run(A, B, Variant::Uncoalesced); }
torch::Tensor matmul_naive(torch::Tensor A, torch::Tensor B) { return run(A, B, Variant::Naive); }
torch::Tensor matmul_tiled(torch::Tensor A, torch::Tensor B) { return run(A, B, Variant::Tiled); }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("matmul_uncoalesced", &matmul_uncoalesced);
    m.def("matmul_naive", &matmul_naive);
    m.def("matmul_tiled", &matmul_tiled);
}
