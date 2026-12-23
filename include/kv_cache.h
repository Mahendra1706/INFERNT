#pragma once

#include "tensor.h"
#include "config.h"
#include <vector>

struct KVCache {
    std::vector<Tensor> k_cache;
    std::vector<Tensor> v_cache;
    int current_seq_len = 0;
    int max_seq_len = 0;

    void allocate(const ModelConfig& config, DType dtype = DType::FP32);
    void reset();
};
