#include "kernels.h"
#include "cuda_utils.h"

namespace {
__device__ __forceinline__ float load_f(const float* p, int i) { return p[i]; }
__device__ __forceinline__ float load_f(const __half* p, int i) { return __half2float(p[i]); }
__device__ __forceinline__ void store_f(float* p, int i, float v) { p[i] = v; }
__device__ __forceinline__ void store_f(__half* p, int i, float v) { p[i] = __float2half(v); }
}  // namespace

template <typename T>
__global__ void residual_add_kernel_impl(T* output, const T* a,
                                         const T* b, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        store_f(output, idx, load_f(a, idx) + load_f(b, idx));
    }
}

void launch_residual_add(float* output, const float* a, const float* b,
                         int num_elements, cudaStream_t stream) {
    if (num_elements <= 0) return;
    int threads = 256;
    int blocks = (num_elements + threads - 1) / threads;
    residual_add_kernel_impl<float><<<blocks, threads, 0, stream>>>(output, a, b, num_elements);
}

void launch_residual_add_fp16(__half* output, const __half* a, const __half* b,
                              int num_elements, cudaStream_t stream) {
    if (num_elements <= 0) return;
    int threads = 256;
    int blocks = (num_elements + threads - 1) / threads;
    residual_add_kernel_impl<__half><<<blocks, threads, 0, stream>>>(output, a, b, num_elements);
}
