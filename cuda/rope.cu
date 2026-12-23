#include "kernels.h"
#include "cuda_utils.h"
#include <cmath>

namespace {
__device__ __forceinline__ float load_f(const float* p, int i) { return p[i]; }
__device__ __forceinline__ float load_f(const __half* p, int i) { return __half2float(p[i]); }
__device__ __forceinline__ void store_f(float* p, int i, float v) { p[i] = v; }
__device__ __forceinline__ void store_f(__half* p, int i, float v) { p[i] = __float2half(v); }
}  // namespace

template <typename T>
__global__ void rope_kernel_impl(T* q, T* k,
                                 int num_q_heads, int num_kv_heads,
                                 int head_dim, int start_position, float theta) {
    int head = blockIdx.x;
    int b = blockIdx.y;
    int d = threadIdx.x;
    int half = head_dim >> 1;
    if (d >= half) return;

    int pos = start_position + b;
    float freq = 1.0f / __powf(theta, static_cast<float>(2 * d) / static_cast<float>(head_dim));
    float angle = static_cast<float>(pos) * freq;
    float sin_val, cos_val;
    __sincosf(angle, &sin_val, &cos_val);

    if (head < num_q_heads) {
        int base = b * num_q_heads * head_dim + head * head_dim;
        int offset0 = base + d;
        int offset1 = base + d + half;
        float q0 = load_f(q, offset0);
        float q1 = load_f(q, offset1);
        store_f(q, offset0, q0 * cos_val - q1 * sin_val);
        store_f(q, offset1, q1 * cos_val + q0 * sin_val);
    }

    if (head < num_kv_heads) {
        int base = b * num_kv_heads * head_dim + head * head_dim;
        int offset0 = base + d;
        int offset1 = base + d + half;
        float k0 = load_f(k, offset0);
        float k1 = load_f(k, offset1);
        store_f(k, offset0, k0 * cos_val - k1 * sin_val);
        store_f(k, offset1, k1 * cos_val + k0 * sin_val);
    }
}

void launch_rope(float* q, float* k,
                 int batch_size, int num_q_heads, int num_kv_heads,
                 int head_dim, int position, float theta,
                 cudaStream_t stream) {
    int max_heads = max(num_q_heads, num_kv_heads);
    int threads = head_dim / 2;
    dim3 grid(max_heads, batch_size);
    rope_kernel_impl<float><<<grid, threads, 0, stream>>>(
        q, k, num_q_heads, num_kv_heads, head_dim, position, theta);
}

void launch_rope_fp16(__half* q, __half* k,
                      int batch_size, int num_q_heads, int num_kv_heads,
                      int head_dim, int position, float theta,
                      cudaStream_t stream) {
    int max_heads = max(num_q_heads, num_kv_heads);
    int threads = head_dim / 2;
    dim3 grid(max_heads, batch_size);
    rope_kernel_impl<__half><<<grid, threads, 0, stream>>>(
        q, k, num_q_heads, num_kv_heads, head_dim, position, theta);
}
