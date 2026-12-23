#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>

// RMSNorm (FP32 & FP16)
void launch_rmsnorm(float* output, const float* input, const float* weight,
                    int batch_size, int hidden_size, float eps,
                    cudaStream_t stream = nullptr);

void launch_rmsnorm_fp16(__half* output, const __half* input, const __half* weight,
                         int batch_size, int hidden_size, float eps,
                         cudaStream_t stream = nullptr);

// Residual Add (FP32 & FP16)
void launch_residual_add(float* output, const float* a, const float* b,
                         int num_elements, cudaStream_t stream = nullptr);

void launch_residual_add_fp16(__half* output, const __half* a, const __half* b,
                              int num_elements, cudaStream_t stream = nullptr);

// RoPE (FP32 & FP16, supports batch_size > 1 with pos = position + b)
void launch_rope(float* q, float* k,
                 int batch_size, int num_q_heads, int num_kv_heads,
                 int head_dim, int position, float theta,
                 cudaStream_t stream = nullptr);

void launch_rope_fp16(__half* q, __half* k,
                      int batch_size, int num_q_heads, int num_kv_heads,
                      int head_dim, int position, float theta,
                      cudaStream_t stream = nullptr);

// Softmax
void launch_softmax(float* output, const float* input,
                    int batch_size, int seq_len,
                    cudaStream_t stream = nullptr);

void launch_softmax_with_mask(float* output, const float* input,
                              int num_heads, int seq_len, int total_seq_len,
                              cudaStream_t stream = nullptr);

// KV Cache Append (fused K+V, single token & batched, FP32 & FP16)
void launch_kv_cache_append(float* k_cache, float* v_cache,
                            const float* k_new, const float* v_new,
                            int num_kv_heads, int head_dim,
                            int max_seq_len, int position,
                            cudaStream_t stream = nullptr);

void launch_kv_cache_append_batch(float* k_cache, float* v_cache,
                                  const float* k_new, const float* v_new,
                                  int num_tokens, int num_kv_heads, int head_dim,
                                  int max_seq_len, int start_position,
                                  cudaStream_t stream = nullptr);

void launch_kv_cache_append_batch_fp16(__half* k_cache, __half* v_cache,
                                       const __half* k_new, const __half* v_new,
                                       int num_tokens, int num_kv_heads, int head_dim,
                                       int max_seq_len, int start_position,
                                       cudaStream_t stream = nullptr);

// GQA Attention (decode two-step & fused batched causal online-softmax, FP32 & FP16)
void launch_attention_scores(float* scores, const float* q, const float* k_cache,
                             int num_q_heads, int num_kv_heads, int head_dim,
                             int seq_len, int max_seq_len, float scale,
                             cudaStream_t stream = nullptr);

void launch_attention_scores_fp16(float* scores, const __half* q, const __half* k_cache,
                                  int num_q_heads, int num_kv_heads, int head_dim,
                                  int seq_len, int max_seq_len, float scale,
                                  cudaStream_t stream = nullptr);

void launch_attention_values(float* output, const float* scores, const float* v_cache,
                             int num_q_heads, int num_kv_heads, int head_dim,
                             int seq_len, int max_seq_len,
                             cudaStream_t stream = nullptr);

void launch_attention_values_fp16(__half* output, const float* scores, const __half* v_cache,
                                  int num_q_heads, int num_kv_heads, int head_dim,
                                  int seq_len, int max_seq_len,
                                  cudaStream_t stream = nullptr);

void launch_causal_attention_batch(float* output, const float* q,
                                   const float* k_cache, const float* v_cache,
                                   int num_tokens, int start_position,
                                   int num_q_heads, int num_kv_heads, int head_dim,
                                   int max_seq_len, float scale,
                                   cudaStream_t stream = nullptr);

void launch_causal_attention_batch_fp16(__half* output, const __half* q,
                                        const __half* k_cache, const __half* v_cache,
                                        int num_tokens, int start_position,
                                        int num_q_heads, int num_kv_heads, int head_dim,
                                        int max_seq_len, float scale,
                                        cudaStream_t stream = nullptr);

// SiLU * Up Activation (FP32 & FP16)
void launch_silu_mul(float* out, const float* gate, const float* up,
                     int num_elements, cudaStream_t stream = nullptr);

void launch_silu_mul_fp16(__half* out, const __half* gate, const __half* up,
                          int num_elements, cudaStream_t stream = nullptr);

// Embedding Lookup (single & batched, FP32 & FP16)
void launch_embedding_lookup(float* output, const float* table,
                             int token_id, int hidden_size,
                             cudaStream_t stream = nullptr);

void launch_embedding_lookup_fp16(__half* output, const __half* table,
                                  int token_id, int hidden_size,
                                  cudaStream_t stream = nullptr);

void launch_embedding_lookup_batch(float* output, const float* table,
                                   const int* token_ids, int num_tokens, int hidden_size,
                                   cudaStream_t stream = nullptr);

void launch_embedding_lookup_batch_fp16(__half* output, const __half* table,
                                        const int* token_ids, int num_tokens, int hidden_size,
                                        cudaStream_t stream = nullptr);

// Argmax Sampling
void launch_argmax(int* out_token, const float* logits,
                   int vocab_size, cudaStream_t stream = nullptr);

// Vectorized 128-bit FP16 Decode GEMV & Fused Projections (M = 1)
void launch_gemv_fp16(const __half* x, const __half* w, __half* out,
                      int N, int K, cudaStream_t stream = nullptr);

void launch_gemv_fp16_to_fp32(const __half* x, const __half* w, float* out,
                              int N, int K, cudaStream_t stream = nullptr);

void launch_gemv_qkv_fp16(const __half* x,
                          const __half* w_q, const __half* w_k, const __half* w_v,
                          __half* q, __half* k, __half* v,
                          int q_size, int kv_size, int K,
                          cudaStream_t stream = nullptr);

void launch_gemv_gate_up_silu_fp16(const __half* x,
                                   const __half* w_gate, const __half* w_up,
                                   __half* out, int inter_size, int hidden_size,
                                   cudaStream_t stream = nullptr);

