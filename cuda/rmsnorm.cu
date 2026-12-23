#include "kernels.h"
#include "cuda_utils.h"

namespace {
__device__ __forceinline__ float load_f(const float* p, int i) { return p[i]; }
__device__ __forceinline__ float load_f(const __half* p, int i) { return __half2float(p[i]); }
__device__ __forceinline__ void store_f(float* p, int i, float v) { p[i] = v; }
__device__ __forceinline__ void store_f(__half* p, int i, float v) { p[i] = __float2half(v); }

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}
}  // namespace

template <typename T>
__global__ void rmsnorm_kernel_impl(T* output, const T* input,
                                    const T* weight, int hidden_size, float eps) {
    int row = blockIdx.x;
    const T* x = input + row * hidden_size;
    T* o = output + row * hidden_size;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float v = load_f(x, i);
        sum_sq += v * v;
    }

    __shared__ float s_warps[32];
    __shared__ float s_inv_rms;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int num_warps = blockDim.x >> 5;

    float warp_sum = warp_reduce_sum(sum_sq);
    if (lane == 0) {
        s_warps[warp_id] = warp_sum;
    }
    __syncthreads();

    float block_sum = (tid < num_warps) ? s_warps[tid] : 0.0f;
    if (warp_id == 0) {
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) {
            s_inv_rms = rsqrtf(block_sum / static_cast<float>(hidden_size) + eps);
        }
    }
    __syncthreads();

    float inv_rms = s_inv_rms;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        store_f(o, i, load_f(x, i) * inv_rms * load_f(weight, i));
    }
}

void launch_rmsnorm(float* output, const float* input, const float* weight,
                    int batch_size, int hidden_size, float eps,
                    cudaStream_t stream) {
    int threads = (hidden_size >= 512) ? 512 : 256;
    rmsnorm_kernel_impl<float><<<batch_size, threads, 0, stream>>>(
        output, input, weight, hidden_size, eps);
}

void launch_rmsnorm_fp16(__half* output, const __half* input, const __half* weight,
                         int batch_size, int hidden_size, float eps,
                         cudaStream_t stream) {
    int threads = (hidden_size >= 512) ? 512 : 256;
    rmsnorm_kernel_impl<__half><<<batch_size, threads, 0, stream>>>(
        output, input, weight, hidden_size, eps);
}
