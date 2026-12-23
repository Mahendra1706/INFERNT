#include "architecture.h"
#include "kernels.h"
#include <stdexcept>
#include <utility>

LlamaArchitecture::LlamaArchitecture(CublasWrapper& cublas)
    : cublas_(cublas), max_batch_size_(1), compute_dtype_(DType::FP32) {}

void LlamaArchitecture::allocate_activations(const ModelConfig& config,
                                             int max_batch_size,
                                             DType dtype) {
    if (dtype != DType::FP32 && dtype != DType::FP16) {
        throw std::runtime_error("LlamaArchitecture only supports FP32 and FP16 compute dtypes");
    }
    config_ = config;
    max_batch_size_ = max_batch_size;
    compute_dtype_ = dtype;

    int hidden_size = config.hidden_size;
    int inter_size = config.intermediate_size;

    hidden_states_ = Tensor::zeros({max_batch_size, hidden_size}, dtype, Device::CUDA);
    next_hidden_states_ = Tensor::zeros({max_batch_size, hidden_size}, dtype, Device::CUDA);
    norm_out_ = Tensor::zeros({max_batch_size, hidden_size}, dtype, Device::CUDA);

    int q_size = config.num_attention_heads * config.head_dim;
    int kv_size = config.num_key_value_heads * config.head_dim;

    q_ = Tensor::zeros({max_batch_size, q_size}, dtype, Device::CUDA);
    k_ = Tensor::zeros({max_batch_size, kv_size}, dtype, Device::CUDA);
    v_ = Tensor::zeros({max_batch_size, kv_size}, dtype, Device::CUDA);

    // Decode attention scores always stay in FP32 for softmax stability
    attn_scores_ = Tensor::zeros({config.num_attention_heads, config.max_seq_len},
                                 DType::FP32, Device::CUDA);
    attn_out_ = Tensor::zeros({max_batch_size, q_size}, dtype, Device::CUDA);

    gate_ = Tensor::zeros({max_batch_size, inter_size}, dtype, Device::CUDA);
    up_ = Tensor::zeros({max_batch_size, inter_size}, dtype, Device::CUDA);
    silu_out_ = Tensor::zeros({max_batch_size, inter_size}, dtype, Device::CUDA);
    mlp_out_ = Tensor::zeros({max_batch_size, hidden_size}, dtype, Device::CUDA);
}

void LlamaArchitecture::forward(const Tensor& input_embeddings,
                                const ModelWeights& weights,
                                KVCache& kv_cache,
                                int position,
                                Tensor& logits) {
    forward_batch(input_embeddings, weights, kv_cache, position, 1, logits);
}

void LlamaArchitecture::forward_batch(const Tensor& input_embeddings,
                                      const ModelWeights& weights,
                                      KVCache& kv_cache,
                                      int start_position,
                                      int num_tokens,
                                      Tensor& logits) {
    if (num_tokens <= 0 || num_tokens > max_batch_size_) {
        throw std::runtime_error("forward_batch num_tokens exceeds allocated max_batch_size");
    }

    Tensor* cur = &hidden_states_;
    Tensor* nxt = &next_hidden_states_;

    for (int i = 0; i < config_.num_layers; i++) {
        const Tensor& layer_in = (i == 0) ? input_embeddings : *cur;
        layer_forward(layer_in, weights.layers[i], kv_cache, start_position, num_tokens, i, *nxt);
        std::swap(cur, nxt);
    }

    const Tensor& final_hidden = (config_.num_layers > 0) ? *cur : input_embeddings;
    size_t last_offset = static_cast<size_t>(num_tokens - 1) * config_.hidden_size;

    if (compute_dtype_ == DType::FP16) {
        const __half* last_row = final_hidden.data_as_half() + last_offset;
        launch_rmsnorm_fp16(norm_out_.data_as_half(), last_row,
                            weights.final_norm.data_as_half(), 1,
                            config_.hidden_size, config_.rms_norm_eps);
        cublas_.gemm_fp16_to_fp32(norm_out_.data_as_half(),
                                  weights.lm_head.data_as_half(),
                                  logits.data_as_float(),
                                  1, config_.vocab_size, config_.hidden_size,
                                  1.0f, 0.0f, false, true);
    } else {
        const float* last_row = final_hidden.data_as_float() + last_offset;
        launch_rmsnorm(norm_out_.data_as_float(), last_row,
                       weights.final_norm.data_as_float(), 1,
                       config_.hidden_size, config_.rms_norm_eps);
        cublas_.gemm(norm_out_.data_as_float(),
                     weights.lm_head.data_as_float(),
                     logits.data_as_float(),
                     1, config_.vocab_size, config_.hidden_size,
                     1.0f, 0.0f, false, true);
    }
}
