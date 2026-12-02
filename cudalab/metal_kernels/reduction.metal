// Metal twin of kernels/reduction.cu
//   CUDA warp (32 threads)   -> Metal SIMD-group (32 threads on Apple GPUs)
//   __shfl_down_sync         -> simd_shuffle_down   (and simd_sum does the whole warp-reduce!)
#include <metal_stdlib>
using namespace metal;

kernel void sum_atomic(constant float* x, device atomic_float* out, constant uint& n,
                       uint i [[thread_position_in_grid]]) {
    if (i < n) atomic_fetch_add_explicit(out, x[i], memory_order_relaxed);
}

// Tree reduction in threadgroup memory. Host launches full 256-thread groups.
kernel void sum_shared(constant float* x, device atomic_float* out, constant uint& n,
                       uint tid [[thread_position_in_threadgroup]],
                       uint tg  [[threadgroup_position_in_grid]],
                       uint tg_size [[threads_per_threadgroup]]) {
    threadgroup float s[1024];
    uint i = tg * tg_size * 2 + tid;
    float v = 0.f;
    if (i < n) v += x[i];
    if (i + tg_size < n) v += x[i + tg_size];
    s[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) atomic_fetch_add_explicit(out, s[0], memory_order_relaxed);
}

// Manual shuffle-based SIMD reduce - the exact mirror of CUDA's warp_reduce_sum.
inline float simd_reduce_manual(float v) {
    for (ushort offset = 16; offset > 0; offset >>= 1) v += simd_shuffle_down(v, offset);
    return v;
}

kernel void sum_simd(constant float* x, device atomic_float* out, constant uint& n,
                     uint gid    [[thread_position_in_grid]],
                     uint stride [[threads_per_grid]],
                     uint lane   [[thread_index_in_simdgroup]],
                     uint sg     [[simdgroup_index_in_threadgroup]],
                     uint nsg    [[simdgroups_per_threadgroup]]) {
    float v = 0.f;
    for (uint i = gid; i < n; i += stride) v += x[i];   // grid-stride accumulate
    v = simd_reduce_manual(v);                          // or simply: v = simd_sum(v);
    threadgroup float sums[32];
    if (lane == 0) sums[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        v = (lane < nsg) ? sums[lane] : 0.f;
        v = simd_sum(v);
        if (lane == 0) atomic_fetch_add_explicit(out, v, memory_order_relaxed);
    }
}
