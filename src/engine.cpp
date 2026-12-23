#include "engine.h"
#include "checkpoint_loader.h"
#include "kernels.h"
#include "cuda_utils.h"
#include <chrono>
#include <iostream>
#include <cmath>
#include <random>
#include <stdexcept>
#include <algorithm>

InferenceEngine::InferenceEngine() : is_loaded_(false) {}

void InferenceEngine::load_model(const std::string& model_dir) {
    std::string config_path = model_dir + "/config.json";
    std::string weights_path = model_dir + "/model.bin";
    std::string tokenizer_path = model_dir + "/tokenizer.bin";
    load_model(CheckpointLoader::load_config(config_path), weights_path, tokenizer_path);
}

void InferenceEngine::load_model(const ModelConfig& config,
                                 const std::string& weights_path,
                                 const std::string& tokenizer_path) {
    config_ = config;
    if (!tokenizer_.load(tokenizer_path)) {
        throw std::runtime_error("Failed to load tokenizer from: " + tokenizer_path);
    }
    ModelWeights loaded_weights;
    CheckpointLoader::load_weights(weights_path, config_, loaded_weights, Device::CUDA);
    initialize(config_, std::move(loaded_weights), std::move(tokenizer_));
}

void InferenceEngine::initialize(const ModelConfig& config,
                                ModelWeights weights,
                                Tokenizer tokenizer) {
    config_ = config;
    weights_ = std::move(weights);
    tokenizer_ = std::move(tokenizer);

    compute_dtype_ = weights_.embedding.is_valid() ? weights_.embedding.dtype() : DType::FP32;
    if (!weights_.layers.empty() && weights_.layers[0].q_proj.is_valid()) {
        compute_dtype_ = weights_.layers[0].q_proj.dtype();
    }

    max_prefill_batch_ = std::min(config_.max_seq_len, 512);
    if (max_prefill_batch_ < 1) max_prefill_batch_ = 1;

    cublas_ = std::make_unique<CublasWrapper>();
    architecture_ = std::make_unique<LlamaArchitecture>(*cublas_);
    architecture_->allocate_activations(config_, max_prefill_batch_, compute_dtype_);

    kv_cache_.allocate(config_, compute_dtype_);

    input_embedding_ = Tensor::zeros({max_prefill_batch_, config_.hidden_size}, compute_dtype_, Device::CUDA);
    logits_ = Tensor::zeros({1, config_.vocab_size}, DType::FP32, Device::CUDA);
    dev_out_token_ = Tensor::zeros({1}, DType::INT32, Device::CUDA);
    dev_prompt_tokens_ = Tensor::zeros({max_prefill_batch_}, DType::INT32, Device::CUDA);
    host_logits_.resize(config_.vocab_size);

    is_loaded_ = true;

    // Warm up cuBLAS/Tensor Cores and custom CUDA kernels so first-token latency is not skewed by lazy init
    if (weights_.embedding.is_valid() && !weights_.layers.empty()) {
        if (max_prefill_batch_ >= 2) {
            architecture_->forward_batch(input_embedding_, weights_, kv_cache_, 0, 2, logits_);
        }
        architecture_->forward(input_embedding_, weights_, kv_cache_, 0, logits_);
        CUDA_CHECK(cudaDeviceSynchronize());
        kv_cache_.reset();
    }
}

void InferenceEngine::run_forward(int token_id, int position) {
    if (!is_loaded_) {
        throw std::runtime_error("Engine model is not loaded");
    }

    if (compute_dtype_ == DType::FP16) {
        launch_embedding_lookup_fp16(input_embedding_.data_as_half(),
                                     weights_.embedding.data_as_half(),
                                     token_id, config_.hidden_size);
    } else {
        launch_embedding_lookup(input_embedding_.data_as_float(),
                                weights_.embedding.data_as_float(),
                                token_id, config_.hidden_size);
    }

    architecture_->forward(input_embedding_, weights_, kv_cache_, position, logits_);
}

void InferenceEngine::run_prefill(const std::vector<int>& prompt_tokens) {
    if (!is_loaded_) {
        throw std::runtime_error("Engine model is not loaded");
    }

    int total = static_cast<int>(prompt_tokens.size());
    int offset = 0;
    while (offset < total) {
        int chunk = std::min(total - offset, max_prefill_batch_);
        CUDA_CHECK(cudaMemcpy(dev_prompt_tokens_.data_as_int(),
                              prompt_tokens.data() + offset,
                              static_cast<size_t>(chunk) * sizeof(int),
                              cudaMemcpyHostToDevice));

        if (compute_dtype_ == DType::FP16) {
            launch_embedding_lookup_batch_fp16(input_embedding_.data_as_half(),
                                               weights_.embedding.data_as_half(),
                                               dev_prompt_tokens_.data_as_int(),
                                               chunk, config_.hidden_size);
        } else {
            launch_embedding_lookup_batch(input_embedding_.data_as_float(),
                                          weights_.embedding.data_as_float(),
                                          dev_prompt_tokens_.data_as_int(),
                                          chunk, config_.hidden_size);
        }

        architecture_->forward_batch(input_embedding_, weights_, kv_cache_,
                                     offset, chunk, logits_);
        offset += chunk;
    }
}

int InferenceEngine::forward_token(int token_id, int position) {
    run_forward(token_id, position);
    return sample_next_token(0.0f);
}

int InferenceEngine::sample_next_token(float temperature) {
    if (temperature <= 0.0f) {
        launch_argmax(dev_out_token_.data_as_int(),
                      logits_.data_as_float(), config_.vocab_size);
        int sampled_token = 0;
        CUDA_CHECK(cudaMemcpy(&sampled_token, dev_out_token_.data_as_int(), sizeof(int), cudaMemcpyDeviceToHost));
        return sampled_token;
    }

    CUDA_CHECK(cudaMemcpy(host_logits_.data(), logits_.data_as_float(),
                          static_cast<size_t>(config_.vocab_size) * sizeof(float),
                          cudaMemcpyDeviceToHost));
    const float* logit_data = host_logits_.data();

    float max_val = -1e30f;
    for (int i = 0; i < config_.vocab_size; i++) {
        if (logit_data[i] > max_val) max_val = logit_data[i];
    }

    std::vector<float> probs(config_.vocab_size);
    float sum_exp = 0.0f;
    for (int i = 0; i < config_.vocab_size; i++) {
        probs[i] = std::exp((logit_data[i] - max_val) / temperature);
        sum_exp += probs[i];
    }

    static std::mt19937 gen(1337);
    std::uniform_real_distribution<float> dis(0.0f, sum_exp);
    float r = dis(gen);

    float cumulative = 0.0f;
    for (int i = 0; i < config_.vocab_size; i++) {
        cumulative += probs[i];
        if (r <= cumulative) {
            return i;
        }
    }
    return config_.vocab_size - 1;
}

std::string InferenceEngine::generate(const std::string& prompt,
                                      const GenerationConfig& gen_config,
                                      GenerationStats* stats) {
    if (!is_loaded_) {
        throw std::runtime_error("Engine model is not loaded");
    }

    auto start_all = std::chrono::high_resolution_clock::now();

    std::vector<int> prompt_tokens = tokenizer_.encode(prompt, true, false);
    if (prompt_tokens.empty()) {
        prompt_tokens.push_back(tokenizer_.bos_id());
    }

    if (config_.max_seq_len > 1 && static_cast<int>(prompt_tokens.size()) >= config_.max_seq_len) {
        prompt_tokens.resize(config_.max_seq_len - 1);
    }

    kv_cache_.reset();
    auto end_tokenize = std::chrono::high_resolution_clock::now();

    auto start_prefill = std::chrono::high_resolution_clock::now();
    run_prefill(prompt_tokens);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto end_prefill = std::chrono::high_resolution_clock::now();

    int next_token = sample_next_token(gen_config.temperature);
    auto end_ttft = std::chrono::high_resolution_clock::now();

    std::string generated_text;
    auto start_decode = std::chrono::high_resolution_clock::now();

    int generated_count = 0;
    for (int step = 0; step < gen_config.max_new_tokens; step++) {
        if (next_token == tokenizer_.eos_id()) {
            break;
        }

        std::string piece = tokenizer_.decode(next_token);
        generated_text += piece;
        if (gen_config.stream_stdout) {
            std::cout << piece << std::flush;
        }
        generated_count++;

        int current_pos = static_cast<int>(prompt_tokens.size()) + step;
        if (current_pos >= config_.max_seq_len - 1) {
            break;
        }

        run_forward(next_token, current_pos);
        next_token = sample_next_token(gen_config.temperature);
    }
    auto end_decode = std::chrono::high_resolution_clock::now();
    auto end_all = std::chrono::high_resolution_clock::now();

    if (stats) {
        stats->prompt_tokens = static_cast<int>(prompt_tokens.size());
        stats->generated_tokens = generated_count;
        stats->tokenize_ms = std::chrono::duration<double, std::milli>(end_tokenize - start_all).count();
        stats->prefill_ms = std::chrono::duration<double, std::milli>(end_prefill - start_prefill).count();
        stats->ttft_ms = std::chrono::duration<double, std::milli>(end_ttft - start_all).count();
        stats->decode_ms = std::chrono::duration<double, std::milli>(end_decode - start_decode).count();
        stats->total_ms = std::chrono::duration<double, std::milli>(end_all - start_all).count();
        stats->prefill_tokens_per_sec = (stats->prompt_tokens > 0 && stats->prefill_ms > 0.0) ?
            (stats->prompt_tokens / (stats->prefill_ms / 1000.0)) : 0.0;
        stats->tokens_per_second = (generated_count > 0 && stats->decode_ms > 0.0) ?
            (generated_count / (stats->decode_ms / 1000.0)) : 0.0;
        stats->ms_per_token = (generated_count > 0) ?
            (stats->decode_ms / generated_count) : 0.0;
        int total_tokens = stats->prompt_tokens + generated_count;
        stats->end_to_end_tokens_per_sec = (total_tokens > 0 && stats->total_ms > 0.0) ?
            (total_tokens / (stats->total_ms / 1000.0)) : 0.0;

        size_t active_weight_bytes = 0;
        for (const auto& lw : weights_.layers) {
            active_weight_bytes += lw.attn_norm.size_bytes() +
                                   lw.q_proj.size_bytes() + lw.k_proj.size_bytes() +
                                   lw.v_proj.size_bytes() + lw.o_proj.size_bytes() +
                                   lw.ffn_norm.size_bytes() +
                                   lw.gate_proj.size_bytes() + lw.up_proj.size_bytes() +
                                   lw.down_proj.size_bytes();
        }
        active_weight_bytes += weights_.final_norm.size_bytes() + weights_.lm_head.size_bytes();

        size_t total_weight_bytes = active_weight_bytes;
        if (weights_.embedding.is_valid() &&
            weights_.embedding.data_ptr() != weights_.lm_head.data_ptr()) {
            total_weight_bytes += weights_.embedding.size_bytes();
        }

        size_t kv_bytes = 0;
        for (const auto& k : kv_cache_.k_cache) kv_bytes += k.size_bytes();
        for (const auto& v : kv_cache_.v_cache) kv_bytes += v.size_bytes();

        stats->weights_mb = total_weight_bytes / (1024.0 * 1024.0);
        stats->kv_cache_mb = kv_bytes / (1024.0 * 1024.0);
        stats->precision = dtype_name(compute_dtype_);
        stats->decode_bandwidth_gb_s = (stats->ms_per_token > 0.0) ?
            ((active_weight_bytes / 1e9) / (stats->ms_per_token / 1000.0)) : 0.0;
    }

    return generated_text;
}

const ModelConfig& InferenceEngine::config() const {
    return config_;
}

const Tokenizer& InferenceEngine::tokenizer() const {
    return tokenizer_;
}

bool InferenceEngine::is_loaded() const {
    return is_loaded_;
}
