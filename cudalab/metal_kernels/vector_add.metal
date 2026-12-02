// Metal twin of kernels/vector_add.cu
//   CUDA: blockIdx.x * blockDim.x + threadIdx.x   ->  Metal: [[thread_position_in_grid]]
#include <metal_stdlib>
using namespace metal;

kernel void vector_add(device float*       out [[buffer(0)]],
                       constant float*     a   [[buffer(1)]],
                       constant float*     b   [[buffer(2)]],
                       constant uint&      n   [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    if (i < n) out[i] = a[i] + b[i];
}

// Grid-stride loop: same idea as CUDA, using grid size instead of blockDim.x * gridDim.x.
kernel void vector_add_grid_stride(device float*   out,
                                   constant float* a,
                                   constant float* b,
                                   constant uint&  n,
                                   uint i      [[thread_position_in_grid]],
                                   uint stride [[threads_per_grid]]) {
    for (; i < n; i += stride) out[i] = a[i] + b[i];
}
