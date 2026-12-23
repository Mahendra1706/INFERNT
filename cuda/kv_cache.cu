#include "kernels.h"
#include "cuda_utils.h"

template <typename T>
__global__ void kv_cache_append_fused_kernel(T* k_cache, T* v_cache,
                                             const T* k_new, const T* v_new,
                                             int num_heads, int head_dim,
                                             int max_seq_len, int start_position) {
    int head = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;

    int pos = start_position + t;
    int cache_offset = head * max_seq_len * head_dim + pos * head_dim + d;
    int new_offset = t * num_heads * head_dim + head * head_dim + d;

    k_cache[cache_offset] = k_new[new_offset];
    v_cache[cache_offset] = v_new[new_offset];
}

void launch_kv_cache_append(float* k_cache, float* v_cache,
                            const float* k_new, const float* v_new,
                            int num_kv_heads, int head_dim,
                            int max_seq_len, int position,
                            cudaStream_t stream) {
    launch_kv_cache_append_batch(k_cache, v_cache, k_new, v_new,
                                 1, num_kv_heads, head_dim, max_seq_len, position, stream);
}

void launch_kv_cache_append_batch(float* k_cache, float* v_cache,
                                  const float* k_new, const float* v_new,
                                  int num_tokens, int num_kv_heads, int head_dim,
                                  int max_seq_len, int start_position,
                                  cudaStream_t stream) {
    dim3 grid(num_kv_heads, num_tokens);
    kv_cache_append_fused_kernel<float><<<grid, head_dim, 0, stream>>>(
        k_cache, v_cache, k_new, v_new, num_kv_heads, head_dim, max_seq_len, start_position);
}

void launch_kv_cache_append_batch_fp16(__half* k_cache, __half* v_cache,
                                       const __half* k_new, const __half* v_new,
                                       int num_tokens, int num_kv_heads, int head_dim,
                                       int max_seq_len, int start_position,
                                       cudaStream_t stream) {
    dim3 grid(num_kv_heads, num_tokens);
    kv_cache_append_fused_kernel<__half><<<grid, head_dim, 0, stream>>>(
        k_cache, v_cache, k_new, v_new, num_kv_heads, head_dim, max_seq_len, start_position);
}
