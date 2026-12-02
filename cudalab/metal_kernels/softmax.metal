// Metal twin of kernels/softmax.cu  - one threadgroup per row.
#include <metal_stdlib>
using namespace metal;

inline float tg_reduce_max(float v, threadgroup float* sh, uint lane, uint sg, uint nsg) {
    v = simd_max(v);
    if (lane == 0) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = (lane < nsg) ? sh[lane] : -INFINITY;
    v = simd_max(v);                                   // every SIMD-group computes the same result
    threadgroup_barrier(mem_flags::mem_threadgroup);   // sh may be reused afterwards
    return v;
}
inline float tg_reduce_sum(float v, threadgroup float* sh, uint lane, uint sg, uint nsg) {
    v = simd_sum(v);
    if (lane == 0) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = (lane < nsg) ? sh[lane] : 0.f;
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v;
}

kernel void softmax(constant float* x, device float* y, constant uint& cols,
                    uint row  [[threadgroup_position_in_grid]],
                    uint tid  [[thread_position_in_threadgroup]],
                    uint tg_size [[threads_per_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint sg   [[simdgroup_index_in_threadgroup]],
                    uint nsg  [[simdgroups_per_threadgroup]]) {
    threadgroup float sh[32];
    constant float* in = x + row * cols;
    device float* out  = y + row * cols;

    float m = -INFINITY;
    for (uint c = tid; c < cols; c += tg_size) m = max(m, in[c]);
    m = tg_reduce_max(m, sh, lane, sg, nsg);

    float s = 0.f;
    for (uint c = tid; c < cols; c += tg_size) s += exp(in[c] - m);
    s = tg_reduce_sum(s, sh, lane, sg, nsg);

    float inv = 1.f / s;
    for (uint c = tid; c < cols; c += tg_size) out[c] = exp(in[c] - m) * inv;
}
