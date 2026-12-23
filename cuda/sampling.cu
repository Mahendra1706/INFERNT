#include "kernels.h"
#include <cfloat>

namespace {
__device__ __forceinline__ void warp_reduce_argmax(float& val, int& idx) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other_val = __shfl_down_sync(0xffffffff, val, offset);
        int other_idx = __shfl_down_sync(0xffffffff, idx, offset);
        if (other_val > val) {
            val = other_val;
            idx = other_idx;
        }
    }
}
}  // namespace

__global__ void argmax_kernel(int* out_token, const float* logits, int vocab_size) {
    __shared__ float s_max[8];
    __shared__ int s_idx[8];

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;

    float max_val = -FLT_MAX;
    int max_idx = 0;

    for (int i = tid; i < vocab_size; i += blockDim.x) {
        float val = logits[i];
        if (val > max_val) {
            max_val = val;
            max_idx = i;
        }
    }

    warp_reduce_argmax(max_val, max_idx);
    if (lane == 0) {
        s_max[warp_id] = max_val;
        s_idx[warp_id] = max_idx;
    }
    __syncthreads();

    float b_val = (tid < 8) ? s_max[tid] : -FLT_MAX;
    int b_idx = (tid < 8) ? s_idx[tid] : 0;
    if (warp_id == 0) {
        warp_reduce_argmax(b_val, b_idx);
        if (lane == 0) {
            *out_token = b_idx;
        }
    }
}

void launch_argmax(int* out_token, const float* logits, int vocab_size, cudaStream_t stream) {
    argmax_kernel<<<1, 256, 0, stream>>>(out_token, logits, vocab_size);
}
