#include "kernels.h"
#include <cmath>

namespace {
__device__ __forceinline__ float load_f(const float* p, int i) { return p[i]; }
__device__ __forceinline__ float load_f(const __half* p, int i) { return __half2float(p[i]); }
__device__ __forceinline__ void store_f(float* p, int i, float v) { p[i] = v; }
__device__ __forceinline__ void store_f(__half* p, int i, float v) { p[i] = __float2half(v); }
}  // namespace

template <typename T>
__global__ void silu_mul_kernel_impl(T* out, const T* gate, const T* up, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float g = load_f(gate, idx);
        float silu = g / (1.0f + expf(-g));
        store_f(out, idx, silu * load_f(up, idx));
    }
}

void launch_silu_mul(float* out, const float* gate, const float* up, int num_elements, cudaStream_t stream) {
    if (num_elements <= 0) return;
    int threads = 256;
    int blocks = (num_elements + threads - 1) / threads;
    silu_mul_kernel_impl<float><<<blocks, threads, 0, stream>>>(out, gate, up, num_elements);
}

void launch_silu_mul_fp16(__half* out, const __half* gate, const __half* up, int num_elements, cudaStream_t stream) {
    if (num_elements <= 0) return;
    int threads = 256;
    int blocks = (num_elements + threads - 1) / threads;
    silu_mul_kernel_impl<__half><<<blocks, threads, 0, stream>>>(out, gate, up, num_elements);
}
