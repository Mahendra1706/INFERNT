#include "kernels.h"
#include "cuda_utils.h"
#include <cfloat>

namespace {
__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}
}  // namespace

__global__ void softmax_kernel(float* output, const float* input, int seq_len) {
    int row = blockIdx.x;
    const float* in_row = input + row * seq_len;
    float* out_row = output + row * seq_len;

    __shared__ float s_warps[8];
    __shared__ float s_scalar;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;

    float max_val = -FLT_MAX;
    for (int i = tid; i < seq_len; i += blockDim.x) {
        max_val = fmaxf(max_val, in_row[i]);
    }
    max_val = warp_reduce_max(max_val);
    if (lane == 0) s_warps[warp_id] = max_val;
    __syncthreads();

    float block_max = (tid < 8) ? s_warps[tid] : -FLT_MAX;
    if (warp_id == 0) {
        block_max = warp_reduce_max(block_max);
        if (lane == 0) s_scalar = block_max;
    }
    __syncthreads();
    max_val = s_scalar;

    float sum_exp = 0.0f;
    for (int i = tid; i < seq_len; i += blockDim.x) {
        sum_exp += expf(in_row[i] - max_val);
    }
    sum_exp = warp_reduce_sum(sum_exp);
    if (lane == 0) s_warps[warp_id] = sum_exp;
    __syncthreads();

    float block_sum = (tid < 8) ? s_warps[tid] : 0.0f;
    if (warp_id == 0) {
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) s_scalar = block_sum;
    }
    __syncthreads();

    float total_sum = s_scalar;
    float inv_sum = 1.0f / (total_sum > 0.0f ? total_sum : 1.0f);
    for (int i = tid; i < seq_len; i += blockDim.x) {
        out_row[i] = expf(in_row[i] - max_val) * inv_sum;
    }
}

__global__ void softmax_causal_kernel(float* output, const float* input,
                                      int seq_len, int total_seq_len) {
    int head = blockIdx.x;
    const float* in_row = input + head * total_seq_len;
    float* out_row = output + head * total_seq_len;

    __shared__ float s_warps[8];
    __shared__ float s_scalar;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;

    float max_val = -FLT_MAX;
    for (int i = tid; i < seq_len; i += blockDim.x) {
        max_val = fmaxf(max_val, in_row[i]);
    }
    max_val = warp_reduce_max(max_val);
    if (lane == 0) s_warps[warp_id] = max_val;
    __syncthreads();

    float block_max = (tid < 8) ? s_warps[tid] : -FLT_MAX;
    if (warp_id == 0) {
        block_max = warp_reduce_max(block_max);
        if (lane == 0) s_scalar = block_max;
    }
    __syncthreads();
    max_val = s_scalar;

    float sum_exp = 0.0f;
    for (int i = tid; i < seq_len; i += blockDim.x) {
        sum_exp += expf(in_row[i] - max_val);
    }
    sum_exp = warp_reduce_sum(sum_exp);
    if (lane == 0) s_warps[warp_id] = sum_exp;
    __syncthreads();

    float block_sum = (tid < 8) ? s_warps[tid] : 0.0f;
    if (warp_id == 0) {
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) s_scalar = block_sum;
    }
    __syncthreads();

    float total_sum = s_scalar;
    float inv_sum = 1.0f / (total_sum > 0.0f ? total_sum : 1.0f);
    for (int i = tid; i < total_seq_len; i += blockDim.x) {
        out_row[i] = (i < seq_len) ? (expf(in_row[i] - max_val) * inv_sum) : 0.0f;
    }
}

void launch_softmax(float* output, const float* input,
                    int batch_size, int seq_len,
                    cudaStream_t stream) {
    softmax_kernel<<<batch_size, 256, 0, stream>>>(output, input, seq_len);
}

void launch_softmax_with_mask(float* output, const float* input,
                              int num_heads, int seq_len, int total_seq_len,
                              cudaStream_t stream) {
    softmax_causal_kernel<<<num_heads, 256, 0, stream>>>(output, input, seq_len, total_seq_len);
}
