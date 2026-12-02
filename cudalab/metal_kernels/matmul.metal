// Metal twin of kernels/matmul.cu  - C[M,N] = A[M,K] @ B[K,N]
//   CUDA __shared__        -> Metal threadgroup
//   CUDA __syncthreads()   -> Metal threadgroup_barrier(mem_flags::mem_threadgroup)
#include <metal_stdlib>
using namespace metal;

constant constexpr uint TILE = 32;

// gid.x walks ROWS: neighbouring threads read A rows K floats apart -> poor memory access.
kernel void matmul_uncoalesced(constant float* A, constant float* B, device float* C,
                               constant uint& M, constant uint& N, constant uint& K,
                               uint2 gid [[thread_position_in_grid]]) {
    uint row = gid.x, col = gid.y;
    if (row >= M || col >= N) return;
    float acc = 0.f;
    for (uint k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
}

// gid.x walks COLUMNS: neighbouring threads read neighbouring B/C addresses.
kernel void matmul_naive(constant float* A, constant float* B, device float* C,
                         constant uint& M, constant uint& N, constant uint& K,
                         uint2 gid [[thread_position_in_grid]]) {
    uint row = gid.y, col = gid.x;
    if (row >= M || col >= N) return;
    float acc = 0.f;
    for (uint k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
}

// Tiled: the threadgroup stages TILE x TILE tiles of A and B in on-chip memory.
// NOTE: the host must launch a grid that's a multiple of TILE, so every threadgroup is full.
kernel void matmul_tiled(constant float* A, constant float* B, device float* C,
                         constant uint& M, constant uint& N, constant uint& K,
                         uint2 tid [[thread_position_in_threadgroup]],
                         uint2 tg  [[threadgroup_position_in_grid]]) {
    threadgroup float As[TILE][TILE];
    threadgroup float Bs[TILE][TILE];
    uint row = tg.y * TILE + tid.y;
    uint col = tg.x * TILE + tid.x;
    float acc = 0.f;
    for (uint t = 0; t < (K + TILE - 1) / TILE; ++t) {
        uint a_col = t * TILE + tid.x;
        uint b_row = t * TILE + tid.y;
        As[tid.y][tid.x] = (row < M && a_col < K) ? A[row * K + a_col] : 0.f;
        Bs[tid.y][tid.x] = (b_row < K && col < N) ? B[b_row * N + col] : 0.f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < TILE; ++k) acc += As[tid.y][k] * Bs[k][tid.x];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < M && col < N) C[row * N + col] = acc;
}
