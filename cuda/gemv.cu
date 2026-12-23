#include "kernels.h"
#include "cuda_utils.h"
#include <cstdint>
#include <cmath>

namespace {
struct __align__(16) Half8 {
    __half2 h[4];
};

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float dot_row_fp16(const __half* __restrict__ x,
                                              const __half* __restrict__ w_row,
                                              int K, int lane) {
    float sum = 0.0f;
    if ((K & 7) == 0 &&
        (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w_row)) & 15) == 0)) {
        const Half8* __restrict__ x8 = reinterpret_cast<const Half8*>(x);
        const Half8* __restrict__ w8 = reinterpret_cast<const Half8*>(w_row);
        const int K8 = K >> 3;
        for (int i = lane; i < K8; i += 32) {
            Half8 xv = x8[i];
            Half8 wv = w8[i];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 xf = __half22float2(xv.h[j]);
                float2 wf = __half22float2(wv.h[j]);
                sum = fmaf(xf.x, wf.x, sum);
                sum = fmaf(xf.y, wf.y, sum);
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            sum = fmaf(__half2float(x[k]), __half2float(w_row[k]), sum);
        }
    }
    return warp_reduce_sum(sum);
}
}  // namespace

__device__ __forceinline__ void store_out(__half* p, int row, float v) { p[row] = __float2half(v); }
__device__ __forceinline__ void store_out(float* p, int row, float v) { p[row] = v; }

template <typename OutT>
__global__ void gemv_fp16_kernel(const __half* __restrict__ x,
                                 const __half* __restrict__ w,
                                 OutT* __restrict__ out,
                                 int N, int K) {
    constexpr int WARPS_PER_BLOCK = 4;
    int row = blockIdx.x * WARPS_PER_BLOCK + (threadIdx.x >> 5);
    if (row >= N) return;

    int lane = threadIdx.x & 31;
    const __half* w_row = w + static_cast<size_t>(row) * K;
    float dot = dot_row_fp16(x, w_row, K, lane);
    if (lane == 0) {
        store_out(out, row, dot);
    }
}

__global__ void gemv_qkv_fp16_kernel(const __half* __restrict__ x,
                                     const __half* __restrict__ w_q,
                                     const __half* __restrict__ w_k,
                                     const __half* __restrict__ w_v,
                                     __half* __restrict__ q,
                                     __half* __restrict__ k,
                                     __half* __restrict__ v,
                                     int q_size, int kv_size, int K) {
    constexpr int WARPS_PER_BLOCK = 4;
    int row = blockIdx.x * WARPS_PER_BLOCK + (threadIdx.x >> 5);
    int total_rows = q_size + 2 * kv_size;
    if (row >= total_rows) return;

    int lane = threadIdx.x & 31;
    const __half* w_row = nullptr;
    __half* out_ptr = nullptr;

    if (row < q_size) {
        w_row = w_q + static_cast<size_t>(row) * K;
        out_ptr = q + row;
    } else if (row < q_size + kv_size) {
        int r = row - q_size;
        w_row = w_k + static_cast<size_t>(r) * K;
        out_ptr = k + r;
    } else {
        int r = row - q_size - kv_size;
        w_row = w_v + static_cast<size_t>(r) * K;
        out_ptr = v + r;
    }

    float dot = dot_row_fp16(x, w_row, K, lane);
    if (lane == 0) {
        *out_ptr = __float2half(dot);
    }
}

__global__ void gemv_gate_up_silu_fp16_kernel(const __half* __restrict__ x,
                                              const __half* __restrict__ w_gate,
                                              const __half* __restrict__ w_up,
                                              __half* __restrict__ out,
                                              int inter_size, int hidden_size) {
    constexpr int WARPS_PER_BLOCK = 4;
    int row = blockIdx.x * WARPS_PER_BLOCK + (threadIdx.x >> 5);
    if (row >= inter_size) return;

    int lane = threadIdx.x & 31;
    const __half* wg_row = w_gate + static_cast<size_t>(row) * hidden_size;
    const __half* wu_row = w_up + static_cast<size_t>(row) * hidden_size;

    float g_sum = 0.0f;
    float u_sum = 0.0f;

    if ((hidden_size & 7) == 0 &&
        (((reinterpret_cast<uintptr_t>(x) |
           reinterpret_cast<uintptr_t>(wg_row) |
           reinterpret_cast<uintptr_t>(wu_row)) & 15) == 0)) {
        const Half8* __restrict__ x8 = reinterpret_cast<const Half8*>(x);
        const Half8* __restrict__ wg8 = reinterpret_cast<const Half8*>(wg_row);
        const Half8* __restrict__ wu8 = reinterpret_cast<const Half8*>(wu_row);
        const int K8 = hidden_size >> 3;
        for (int i = lane; i < K8; i += 32) {
            Half8 xv = x8[i];
            Half8 gv = wg8[i];
            Half8 uv = wu8[i];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 xf = __half22float2(xv.h[j]);
                float2 gf = __half22float2(gv.h[j]);
                float2 uf = __half22float2(uv.h[j]);
                g_sum = fmaf(xf.x, gf.x, g_sum);
                g_sum = fmaf(xf.y, gf.y, g_sum);
                u_sum = fmaf(xf.x, uf.x, u_sum);
                u_sum = fmaf(xf.y, uf.y, u_sum);
            }
        }
    } else {
        for (int k = lane; k < hidden_size; k += 32) {
            float xv = __half2float(x[k]);
            g_sum = fmaf(xv, __half2float(wg_row[k]), g_sum);
            u_sum = fmaf(xv, __half2float(wu_row[k]), u_sum);
        }
    }

    float g_dot = warp_reduce_sum(g_sum);
    float u_dot = warp_reduce_sum(u_sum);
    if (lane == 0) {
        float silu = g_dot / (1.0f + expf(-g_dot));
        out[row] = __float2half(silu * u_dot);
    }
}

void launch_gemv_fp16(const __half* x, const __half* w, __half* out,
                      int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    constexpr int WARPS_PER_BLOCK = 4;
    int blocks = (N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    gemv_fp16_kernel<__half><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(x, w, out, N, K);
}

void launch_gemv_fp16_to_fp32(const __half* x, const __half* w, float* out,
                              int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    constexpr int WARPS_PER_BLOCK = 4;
    int blocks = (N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    gemv_fp16_kernel<float><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(x, w, out, N, K);
}

void launch_gemv_qkv_fp16(const __half* x,
                          const __half* w_q, const __half* w_k, const __half* w_v,
                          __half* q, __half* k, __half* v,
                          int q_size, int kv_size, int K, cudaStream_t stream) {
    int total_rows = q_size + 2 * kv_size;
    if (total_rows <= 0 || K <= 0) return;
    constexpr int WARPS_PER_BLOCK = 4;
    int blocks = (total_rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    gemv_qkv_fp16_kernel<<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
        x, w_q, w_k, w_v, q, k, v, q_size, kv_size, K);
}

void launch_gemv_gate_up_silu_fp16(const __half* x,
                                   const __half* w_gate, const __half* w_up,
                                   __half* out, int inter_size, int hidden_size,
                                   cudaStream_t stream) {
    if (inter_size <= 0 || hidden_size <= 0) return;
    constexpr int WARPS_PER_BLOCK = 4;
    int blocks = (inter_size + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    gemv_gate_up_silu_fp16_kernel<<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
        x, w_gate, w_up, out, inter_size, hidden_size);
}
