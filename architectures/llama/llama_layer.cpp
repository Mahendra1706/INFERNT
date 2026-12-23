#include "architecture.h"
#include "kernels.h"
#include <cmath>

void LlamaArchitecture::layer_forward(const Tensor& hidden_states,
                                      const TransformerLayerWeights& layer_weights,
                                      KVCache& kv_cache,
                                      int start_position,
                                      int num_tokens,
                                      int layer_idx,
                                      Tensor& next_hidden_states) {
    const int hidden = config_.hidden_size;
    const int q_size = config_.num_attention_heads * config_.head_dim;
    const int kv_size = config_.num_key_value_heads * config_.head_dim;
    const int inter = config_.intermediate_size;
    const float scale = 1.0f / std::sqrt(static_cast<float>(config_.head_dim));

    if (compute_dtype_ == DType::FP16) {
        const __half* h_in = hidden_states.data_as_half();
        __half* h_out = next_hidden_states.data_as_half();
        __half* norm_p = norm_out_.data_as_half();
        __half* q_p = q_.data_as_half();
        __half* k_p = k_.data_as_half();
        __half* v_p = v_.data_as_half();
        __half* attn_p = attn_out_.data_as_half();
        __half* gate_p = gate_.data_as_half();
        __half* up_p = up_.data_as_half();
        __half* silu_p = silu_out_.data_as_half();
        __half* mlp_p = mlp_out_.data_as_half();

        launch_rmsnorm_fp16(norm_p, h_in, layer_weights.attn_norm.data_as_half(),
                            num_tokens, hidden, config_.rms_norm_eps);

        if (num_tokens == 1) {
            launch_gemv_qkv_fp16(norm_p,
                                 layer_weights.q_proj.data_as_half(),
                                 layer_weights.k_proj.data_as_half(),
                                 layer_weights.v_proj.data_as_half(),
                                 q_p, k_p, v_p, q_size, kv_size, hidden);
        } else {
            cublas_.gemm_fp16(norm_p, layer_weights.q_proj.data_as_half(), q_p,
                              num_tokens, q_size, hidden, 1.0f, 0.0f, false, true);
            cublas_.gemm_fp16(norm_p, layer_weights.k_proj.data_as_half(), k_p,
                              num_tokens, kv_size, hidden, 1.0f, 0.0f, false, true);
            cublas_.gemm_fp16(norm_p, layer_weights.v_proj.data_as_half(), v_p,
                              num_tokens, kv_size, hidden, 1.0f, 0.0f, false, true);
        }

        launch_rope_fp16(q_p, k_p, num_tokens,
                         config_.num_attention_heads, config_.num_key_value_heads,
                         config_.head_dim, start_position, config_.rope_theta);

        __half* k_cache_layer = kv_cache.k_cache[layer_idx].data_as_half();
        __half* v_cache_layer = kv_cache.v_cache[layer_idx].data_as_half();

        launch_kv_cache_append_batch_fp16(k_cache_layer, v_cache_layer, k_p, v_p,
                                          num_tokens, config_.num_key_value_heads,
                                          config_.head_dim, config_.max_seq_len, start_position);

        if (num_tokens == 1) {
            int seq_len = start_position + 1;
            launch_attention_scores_fp16(attn_scores_.data_as_float(), q_p, k_cache_layer,
                                         config_.num_attention_heads, config_.num_key_value_heads,
                                         config_.head_dim, seq_len, config_.max_seq_len, scale);
            launch_softmax(attn_scores_.data_as_float(), attn_scores_.data_as_float(),
                           config_.num_attention_heads, seq_len);
            launch_attention_values_fp16(attn_p, attn_scores_.data_as_float(), v_cache_layer,
                                         config_.num_attention_heads, config_.num_key_value_heads,
                                         config_.head_dim, seq_len, config_.max_seq_len);

            launch_gemv_fp16(attn_p, layer_weights.o_proj.data_as_half(), norm_p, hidden, q_size);
        } else {
            launch_causal_attention_batch_fp16(attn_p, q_p, k_cache_layer, v_cache_layer,
                                               num_tokens, start_position,
                                               config_.num_attention_heads, config_.num_key_value_heads,
                                               config_.head_dim, config_.max_seq_len, scale);

            cublas_.gemm_fp16(attn_p, layer_weights.o_proj.data_as_half(), norm_p,
                              num_tokens, hidden, q_size, 1.0f, 0.0f, false, true);
        }

        launch_residual_add_fp16(h_out, h_in, norm_p, num_tokens * hidden);

        launch_rmsnorm_fp16(norm_p, h_out, layer_weights.ffn_norm.data_as_half(),
                            num_tokens, hidden, config_.rms_norm_eps);

        if (num_tokens == 1) {
            launch_gemv_gate_up_silu_fp16(norm_p,
                                          layer_weights.gate_proj.data_as_half(),
                                          layer_weights.up_proj.data_as_half(),
                                          silu_p, inter, hidden);
            launch_gemv_fp16(silu_p, layer_weights.down_proj.data_as_half(), mlp_p, hidden, inter);
        } else {
            cublas_.gemm_fp16(norm_p, layer_weights.gate_proj.data_as_half(), gate_p,
                              num_tokens, inter, hidden, 1.0f, 0.0f, false, true);
            cublas_.gemm_fp16(norm_p, layer_weights.up_proj.data_as_half(), up_p,
                              num_tokens, inter, hidden, 1.0f, 0.0f, false, true);

            launch_silu_mul_fp16(silu_p, gate_p, up_p, num_tokens * inter);

            cublas_.gemm_fp16(silu_p, layer_weights.down_proj.data_as_half(), mlp_p,
                              num_tokens, hidden, inter, 1.0f, 0.0f, false, true);
        }

        launch_residual_add_fp16(h_out, h_out, mlp_p, num_tokens * hidden);
    } else {
        const float* h_in = hidden_states.data_as_float();
        float* h_out = next_hidden_states.data_as_float();
        float* norm_p = norm_out_.data_as_float();
        float* q_p = q_.data_as_float();
        float* k_p = k_.data_as_float();
        float* v_p = v_.data_as_float();
        float* attn_p = attn_out_.data_as_float();
        float* gate_p = gate_.data_as_float();
        float* up_p = up_.data_as_float();
        float* silu_p = silu_out_.data_as_float();
        float* mlp_p = mlp_out_.data_as_float();

        launch_rmsnorm(norm_p, h_in, layer_weights.attn_norm.data_as_float(),
                       num_tokens, hidden, config_.rms_norm_eps);

        cublas_.gemm(norm_p, layer_weights.q_proj.data_as_float(), q_p,
                     num_tokens, q_size, hidden, 1.0f, 0.0f, false, true);
        cublas_.gemm(norm_p, layer_weights.k_proj.data_as_float(), k_p,
                     num_tokens, kv_size, hidden, 1.0f, 0.0f, false, true);
        cublas_.gemm(norm_p, layer_weights.v_proj.data_as_float(), v_p,
                     num_tokens, kv_size, hidden, 1.0f, 0.0f, false, true);

        launch_rope(q_p, k_p, num_tokens,
                    config_.num_attention_heads, config_.num_key_value_heads,
                    config_.head_dim, start_position, config_.rope_theta);

        float* k_cache_layer = kv_cache.k_cache[layer_idx].data_as_float();
        float* v_cache_layer = kv_cache.v_cache[layer_idx].data_as_float();

        launch_kv_cache_append_batch(k_cache_layer, v_cache_layer, k_p, v_p,
                                     num_tokens, config_.num_key_value_heads,
                                     config_.head_dim, config_.max_seq_len, start_position);

        if (num_tokens == 1) {
            int seq_len = start_position + 1;
            launch_attention_scores(attn_scores_.data_as_float(), q_p, k_cache_layer,
                                    config_.num_attention_heads, config_.num_key_value_heads,
                                    config_.head_dim, seq_len, config_.max_seq_len, scale);
            launch_softmax(attn_scores_.data_as_float(), attn_scores_.data_as_float(),
                           config_.num_attention_heads, seq_len);
            launch_attention_values(attn_p, attn_scores_.data_as_float(), v_cache_layer,
                                    config_.num_attention_heads, config_.num_key_value_heads,
                                    config_.head_dim, seq_len, config_.max_seq_len);
        } else {
            launch_causal_attention_batch(attn_p, q_p, k_cache_layer, v_cache_layer,
                                          num_tokens, start_position,
                                          config_.num_attention_heads, config_.num_key_value_heads,
                                          config_.head_dim, config_.max_seq_len, scale);
        }

        cublas_.gemm(attn_p, layer_weights.o_proj.data_as_float(), norm_p,
                     num_tokens, hidden, q_size, 1.0f, 0.0f, false, true);

        launch_residual_add(h_out, h_in, norm_p, num_tokens * hidden);

        launch_rmsnorm(norm_p, h_out, layer_weights.ffn_norm.data_as_float(),
                       num_tokens, hidden, config_.rms_norm_eps);

        cublas_.gemm(norm_p, layer_weights.gate_proj.data_as_float(), gate_p,
                     num_tokens, inter, hidden, 1.0f, 0.0f, false, true);
        cublas_.gemm(norm_p, layer_weights.up_proj.data_as_float(), up_p,
                     num_tokens, inter, hidden, 1.0f, 0.0f, false, true);

        launch_silu_mul(silu_p, gate_p, up_p, num_tokens * inter);

        cublas_.gemm(silu_p, layer_weights.down_proj.data_as_float(), mlp_p,
                     num_tokens, hidden, inter, 1.0f, 0.0f, false, true);

        launch_residual_add(h_out, h_out, mlp_p, num_tokens * hidden);
    }
}
