#include "kernels.h"
#include "cuda_utils.h"
#include <cfloat>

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

// Warp-per-(q_head, pos) coalesced GQA attention scores.
// Fixes seq_len > 1024 truncation and eliminates head_dim-strided K-cache reads.
template <typename T>
__global__ void attention_scores_coalesced_kernel(float* scores, const T* q,
                                                  const T* k_cache,
                                                  int num_q_heads, int num_kv_heads,
                                                  int head_dim, int seq_len,
                                                  int max_seq_len, float scale) {
    constexpr int WARPS_PER_BLOCK = 8;
    int q_head = blockIdx.y;
    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int pos = blockIdx.x * WARPS_PER_BLOCK + warp_in_block;

    int kv_head = q_head / (num_q_heads / num_kv_heads);
    const T* q_vec = q + q_head * head_dim;

    float dot = 0.0f;
    if (pos < seq_len) {
        const T* k_vec = k_cache + kv_head * max_seq_len * head_dim + pos * head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            dot += load_f(q_vec, d) * load_f(k_vec, d);
        }
    }

    dot = warp_reduce_sum(dot);

    if (pos < seq_len && lane == 0) {
        scores[q_head * seq_len + pos] = dot * scale;
    }
}

template <typename T>
__global__ void attention_values_kernel_impl(T* output, const float* scores,
                                             const T* v_cache,
                                             int num_q_heads, int num_kv_heads,
                                             int head_dim, int seq_len,
                                             int max_seq_len) {
    int q_head = blockIdx.x;
    int kv_head = q_head / (num_q_heads / num_kv_heads);
    int d = threadIdx.x;
    if (d >= head_dim) return;

    const float* s = scores + q_head * seq_len;
    const T* v_base = v_cache + kv_head * max_seq_len * head_dim + d;
    float sum = 0.0f;
    #pragma unroll 4
    for (int pos = 0; pos < seq_len; pos++) {
        sum += s[pos] * load_f(v_base, pos * head_dim);
    }

    store_f(output, q_head * head_dim + d, sum);
}

// Fused online-softmax causal GQA attention for batched prefill (zero N x N score buffer).
// One block handles one (token_idx, q_head) pair using 4 warps cooperating over K tiles.
template <typename T>
__global__ void causal_attention_batch_kernel_impl(T* output, const T* q,
                                                   const T* k_cache, const T* v_cache,
                                                   int start_position,
                                                   int num_q_heads, int num_kv_heads,
                                                   int head_dim, int max_seq_len, float scale) {
    constexpr int NUM_WARPS = 4;  // 128 threads/block
    int t = blockIdx.x;
    int q_head = blockIdx.y;
    int kv_head = q_head / (num_q_heads / num_kv_heads);
    int q_pos = start_position + t;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;

    extern __shared__ float smem[];
    float* s_q = smem;                          // [head_dim]
    float* s_acc = smem + head_dim;             // [head_dim]
    float* s_scores = smem + 2 * head_dim;      // [NUM_WARPS]
    float* s_state = s_scores + NUM_WARPS;      // [2]: s_m, s_l

    const T* q_vec = q + t * num_q_heads * head_dim + q_head * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        s_q[d] = load_f(q_vec, d);
        s_acc[d] = 0.0f;
    }
    if (tid == 0) {
        s_state[0] = -FLT_MAX;
        s_state[1] = 0.0f;
    }
    __syncthreads();

    const T* k_base = k_cache + kv_head * max_seq_len * head_dim;
    const T* v_base = v_cache + kv_head * max_seq_len * head_dim;

    for (int tile_start = 0; tile_start <= q_pos; tile_start += NUM_WARPS) {
        int k_pos = tile_start + warp_id;
        float dot = 0.0f;
        if (k_pos <= q_pos) {
            const T* k_vec = k_base + k_pos * head_dim;
            for (int d = lane; d < head_dim; d += 32) {
                dot += s_q[d] * load_f(k_vec, d);
            }
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            s_scores[warp_id] = (k_pos <= q_pos) ? (dot * scale) : -FLT_MAX;
        }
        __syncthreads();

        int valid_w = min(NUM_WARPS, q_pos + 1 - tile_start);
        float m_old = s_state[0];
        float l_old = s_state[1];

        float m_tile = -FLT_MAX;
        for (int w = 0; w < valid_w; w++) {
            m_tile = fmaxf(m_tile, s_scores[w]);
        }
        float m_new = fmaxf(m_old, m_tile);
        float alpha = (m_old == -FLT_MAX) ? 0.0f : expf(m_old - m_new);

        float p[NUM_WARPS];
        float sum_p = 0.0f;
        for (int w = 0; w < valid_w; w++) {
            p[w] = expf(s_scores[w] - m_new);
            sum_p += p[w];
        }
        float l_new = l_old * alpha + sum_p;

        for (int d = tid; d < head_dim; d += blockDim.x) {
            float acc_d = s_acc[d] * alpha;
            for (int w = 0; w < valid_w; w++) {
                acc_d += p[w] * load_f(v_base + (tile_start + w) * head_dim, d);
            }
            s_acc[d] = acc_d;
        }

        if (tid == 0) {
            s_state[0] = m_new;
            s_state[1] = l_new;
        }
        __syncthreads();
    }

    float inv_l = 1.0f / (s_state[1] > 0.0f ? s_state[1] : 1.0f);
    T* out_vec = output + t * num_q_heads * head_dim + q_head * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        store_f(out_vec, d, s_acc[d] * inv_l);
    }
}

void launch_attention_scores(float* scores, const float* q, const float* k_cache,
                             int num_q_heads, int num_kv_heads, int head_dim,
                             int seq_len, int max_seq_len, float scale,
                             cudaStream_t stream) {
    if (seq_len <= 0 || num_q_heads <= 0) return;
    constexpr int WARPS_PER_BLOCK = 8;
    dim3 grid((seq_len + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, num_q_heads);
    attention_scores_coalesced_kernel<float><<<grid, WARPS_PER_BLOCK * 32, 0, stream>>>(
        scores, q, k_cache, num_q_heads, num_kv_heads, head_dim, seq_len, max_seq_len, scale);
}

void launch_attention_scores_fp16(float* scores, const __half* q, const __half* k_cache,
                                  int num_q_heads, int num_kv_heads, int head_dim,
                                  int seq_len, int max_seq_len, float scale,
                                  cudaStream_t stream) {
    if (seq_len <= 0 || num_q_heads <= 0) return;
    constexpr int WARPS_PER_BLOCK = 8;
    dim3 grid((seq_len + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, num_q_heads);
    attention_scores_coalesced_kernel<__half><<<grid, WARPS_PER_BLOCK * 32, 0, stream>>>(
        scores, q, k_cache, num_q_heads, num_kv_heads, head_dim, seq_len, max_seq_len, scale);
}

void launch_attention_values(float* output, const float* scores,
                             const float* v_cache,
                             int num_q_heads, int num_kv_heads, int head_dim,
                             int seq_len, int max_seq_len,
                             cudaStream_t stream) {
    attention_values_kernel_impl<float><<<num_q_heads, head_dim, 0, stream>>>(
        output, scores, v_cache, num_q_heads, num_kv_heads, head_dim, seq_len, max_seq_len);
}

void launch_attention_values_fp16(__half* output, const float* scores,
                                  const __half* v_cache,
                                  int num_q_heads, int num_kv_heads, int head_dim,
                                  int seq_len, int max_seq_len,
                                  cudaStream_t stream) {
    attention_values_kernel_impl<__half><<<num_q_heads, head_dim, 0, stream>>>(
        output, scores, v_cache, num_q_heads, num_kv_heads, head_dim, seq_len, max_seq_len);
}

void launch_causal_attention_batch(float* output, const float* q,
                                   const float* k_cache, const float* v_cache,
                                   int num_tokens, int start_position,
                                   int num_q_heads, int num_kv_heads, int head_dim,
                                   int max_seq_len, float scale,
                                   cudaStream_t stream) {
    dim3 grid(num_tokens, num_q_heads);
    size_t smem_bytes = static_cast<size_t>(2 * head_dim + 6) * sizeof(float);
    causal_attention_batch_kernel_impl<float><<<grid, 128, smem_bytes, stream>>>(
        output, q, k_cache, v_cache, start_position,
        num_q_heads, num_kv_heads, head_dim, max_seq_len, scale);
}

void launch_causal_attention_batch_fp16(__half* output, const __half* q,
                                        const __half* k_cache, const __half* v_cache,
                                        int num_tokens, int start_position,
                                        int num_q_heads, int num_kv_heads, int head_dim,
                                        int max_seq_len, float scale,
                                        cudaStream_t stream) {
    dim3 grid(num_tokens, num_q_heads);
    size_t smem_bytes = static_cast<size_t>(2 * head_dim + 6) * sizeof(float);
    causal_attention_batch_kernel_impl<__half><<<grid, 128, smem_bytes, stream>>>(
        output, q, k_cache, v_cache, start_position,
        num_q_heads, num_kv_heads, head_dim, max_seq_len, scale);
}
