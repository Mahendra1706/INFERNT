#include "checkpoint_loader.h"
#include "cuda_utils.h"
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <memory>

namespace {
std::string extract_json_string(const std::string& content, const std::string& key) {
    size_t key_pos = content.find("\"" + key + "\"");
    if (key_pos == std::string::npos) return "";
    size_t colon_pos = content.find(':', key_pos);
    if (colon_pos == std::string::npos) return "";
    size_t quote_start = content.find('\"', colon_pos);
    if (quote_start == std::string::npos) return "";
    size_t quote_end = content.find('\"', quote_start + 1);
    if (quote_end == std::string::npos) return "";
    return content.substr(quote_start + 1, quote_end - quote_start - 1);
}

double extract_json_number(const std::string& content, const std::string& key, double default_val = 0.0) {
    size_t key_pos = content.find("\"" + key + "\"");
    if (key_pos == std::string::npos) return default_val;
    size_t colon_pos = content.find(':', key_pos);
    if (colon_pos == std::string::npos) return default_val;
    size_t val_start = content.find_first_of("-0123456789.", colon_pos);
    if (val_start == std::string::npos) return default_val;
    size_t val_end = content.find_first_not_of("-0123456789.eE+", val_start);
    std::string val_str = (val_end == std::string::npos) ?
                          content.substr(val_start) :
                          content.substr(val_start, val_end - val_start);
    try {
        return std::stod(val_str);
    } catch (...) {
        return default_val;
    }
}

template <typename T>
void read_exact(std::ifstream& file, T* dst, size_t count = 1) {
    if (!file.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(count * sizeof(T)))) {
        throw std::runtime_error("Unexpected EOF or read error in weights file");
    }
}

Tensor* resolve_weight_slot(const std::string& name, const ModelConfig& config, ModelWeights& weights) {
    if (name == "model.embed_tokens.weight") return &weights.embedding;
    if (name == "model.norm.weight") return &weights.final_norm;
    if (name == "lm_head.weight") return &weights.lm_head;

    constexpr const char* prefix = "model.layers.";
    constexpr size_t prefix_len = 13;
    if (name.rfind(prefix, 0) != 0) return nullptr;

    size_t dot_pos = name.find('.', prefix_len);
    if (dot_pos == std::string::npos || dot_pos == prefix_len) return nullptr;

    int layer_idx = -1;
    try {
        layer_idx = std::stoi(name.substr(prefix_len, dot_pos - prefix_len));
    } catch (...) {
        return nullptr;
    }
    if (layer_idx < 0 || layer_idx >= config.num_layers) return nullptr;

    std::string sub = name.substr(dot_pos + 1);
    auto& lw = weights.layers[layer_idx];
    if (sub == "input_layernorm.weight") return &lw.attn_norm;
    if (sub == "self_attn.q_proj.weight") return &lw.q_proj;
    if (sub == "self_attn.k_proj.weight") return &lw.k_proj;
    if (sub == "self_attn.v_proj.weight") return &lw.v_proj;
    if (sub == "self_attn.o_proj.weight") return &lw.o_proj;
    if (sub == "post_attention_layernorm.weight") return &lw.ffn_norm;
    if (sub == "mlp.gate_proj.weight") return &lw.gate_proj;
    if (sub == "mlp.up_proj.weight") return &lw.up_proj;
    if (sub == "mlp.down_proj.weight") return &lw.down_proj;
    return nullptr;
}

DType parse_dtype(uint32_t code) {
    switch (code) {
        case 0: return DType::FP32;
        case 1: return DType::FP16;
        case 2: return DType::BF16;
        case 3: return DType::INT32;
        case 4: return DType::INT64;
        case 5: return DType::UINT8;
        default: throw std::runtime_error("Unsupported tensor dtype code in checkpoint");
    }
}

struct TensorDescriptor {
    std::string name;
    DType dtype;
    std::vector<int> shape;
    uint64_t data_offset;
    uint64_t data_bytes;
};

// RAII double-buffered pinned host staging + async CUDA copy stream
struct PinnedUploadContext {
    cudaStream_t stream = nullptr;
    void* buf[2] = {nullptr, nullptr};
    size_t cap[2] = {0, 0};
    cudaEvent_t done[2] = {nullptr, nullptr};
    int cur = 0;

    PinnedUploadContext(size_t initial_bytes) {
        CUDA_CHECK(cudaStreamCreate(&stream));
        for (int i = 0; i < 2; i++) {
            CUDA_CHECK(cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming));
            if (initial_bytes > 0) {
                CUDA_CHECK(cudaMallocHost(&buf[i], initial_bytes));
                cap[i] = initial_bytes;
            }
        }
    }

    ~PinnedUploadContext() {
        if (stream) cudaStreamSynchronize(stream);
        for (int i = 0; i < 2; i++) {
            if (done[i]) cudaEventDestroy(done[i]);
            if (buf[i]) cudaFreeHost(buf[i]);
        }
        if (stream) cudaStreamDestroy(stream);
    }

    void* acquire_staging(size_t bytes) {
        CUDA_CHECK(cudaEventSynchronize(done[cur]));
        if (cap[cur] < bytes) {
            if (buf[cur]) {
                CUDA_CHECK(cudaFreeHost(buf[cur]));
                buf[cur] = nullptr;
            }
            CUDA_CHECK(cudaMallocHost(&buf[cur], bytes));
            cap[cur] = bytes;
        }
        return buf[cur];
    }

    void submit_and_advance(void* dst_gpu, size_t bytes) {
        CUDA_CHECK(cudaMemcpyAsync(dst_gpu, buf[cur], bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaEventRecord(done[cur], stream));
        cur ^= 1;
    }

    void sync() {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
};
}

ModelConfig CheckpointLoader::load_config(const std::string& config_path) {
    std::ifstream file(config_path);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open config file: " + config_path);
    }

    std::stringstream buffer;
    buffer << file.rdbuf();
    std::string content = buffer.str();

    ModelConfig config;
    config.architecture = extract_json_string(content, "architecture");
    if (config.architecture.empty()) {
        config.architecture = "LlamaForCausalLM";
    }

    config.vocab_size = static_cast<int>(extract_json_number(content, "vocab_size"));
    config.hidden_size = static_cast<int>(extract_json_number(content, "hidden_size"));
    config.num_layers = static_cast<int>(extract_json_number(content, "num_layers"));
    config.num_attention_heads = static_cast<int>(extract_json_number(content, "num_attention_heads"));
    config.num_key_value_heads = static_cast<int>(extract_json_number(content, "num_key_value_heads"));
    config.intermediate_size = static_cast<int>(extract_json_number(content, "intermediate_size"));
    config.max_seq_len = static_cast<int>(extract_json_number(content, "max_seq_len", 2048));
    config.rms_norm_eps = static_cast<float>(extract_json_number(content, "rms_norm_eps", 1e-5));
    config.rope_theta = static_cast<float>(extract_json_number(content, "rope_theta", 10000.0));

    config.derive_computed_fields();
    config.validate();
    return config;
}

void CheckpointLoader::load_weights(const std::string& weights_path,
                                   const ModelConfig& config,
                                   ModelWeights& weights,
                                   Device target_device) {
    std::ifstream file(weights_path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open weights file: " + weights_path);
    }

    uint32_t magic = 0;
    uint32_t version = 0;
    uint32_t tensor_count = 0;

    read_exact(file, &magic);
    read_exact(file, &version);
    read_exact(file, &tensor_count);

    if (magic != 0x494E4654) {
        throw std::runtime_error("Invalid model binary magic number");
    }
    if (version != 1 && version != 2) {
        throw std::runtime_error("Unsupported model binary version");
    }

    weights.layers.resize(config.num_layers);

    if (version == 2) {
        uint32_t flags = 0;
        read_exact(file, &flags);
        (void)flags;

        std::vector<TensorDescriptor> descriptors;
        descriptors.reserve(tensor_count);
        size_t max_bytes = 0;

        for (uint32_t t = 0; t < tensor_count; t++) {
            int32_t name_len = 0;
            read_exact(file, &name_len);
            if (name_len <= 0 || name_len > 4096) {
                throw std::runtime_error("Invalid tensor name length in v2 checkpoint");
            }
            std::string name(name_len, '\0');
            if (!file.read(&name[0], name_len)) {
                throw std::runtime_error("Failed reading tensor name");
            }

            uint32_t dtype_code = 0;
            int32_t num_dims = 0;
            read_exact(file, &dtype_code);
            read_exact(file, &num_dims);
            if (num_dims <= 0 || num_dims > 8) {
                throw std::runtime_error("Invalid tensor ndims in v2 checkpoint");
            }

            std::vector<int> shape(num_dims);
            int64_t expected_elements = 1;
            for (int i = 0; i < num_dims; i++) {
                int32_t dim = 0;
                read_exact(file, &dim);
                if (dim <= 0) {
                    throw std::runtime_error("Invalid non-positive tensor dimension");
                }
                shape[i] = dim;
                expected_elements *= dim;
            }

            int64_t num_elements = 0;
            uint64_t data_offset = 0;
            uint64_t data_bytes = 0;
            read_exact(file, &num_elements);
            read_exact(file, &data_offset);
            read_exact(file, &data_bytes);

            DType dt = parse_dtype(dtype_code);
            if (num_elements != expected_elements ||
                data_bytes != static_cast<uint64_t>(num_elements) * dtype_size(dt)) {
                throw std::runtime_error("Tensor size mismatch in v2 checkpoint: " + name);
            }

            max_bytes = std::max(max_bytes, static_cast<size_t>(data_bytes));
            descriptors.push_back({std::move(name), dt, std::move(shape), data_offset, data_bytes});
        }

        if (target_device == Device::CUDA) {
            PinnedUploadContext uploader(max_bytes);
            for (const auto& desc : descriptors) {
                Tensor* slot = resolve_weight_slot(desc.name, config, weights);
                if (!slot) continue;

                file.seekg(static_cast<std::streamoff>(desc.data_offset), std::ios::beg);
                void* host_buf = uploader.acquire_staging(desc.data_bytes);
                if (!file.read(static_cast<char*>(host_buf), static_cast<std::streamsize>(desc.data_bytes))) {
                    throw std::runtime_error("Failed reading tensor payload: " + desc.name);
                }

                Tensor gpu_tensor = Tensor::empty(desc.shape, desc.dtype, Device::CUDA);
                uploader.submit_and_advance(gpu_tensor.data_ptr(), desc.data_bytes);
                *slot = std::move(gpu_tensor);
            }
            uploader.sync();
        } else {
            for (const auto& desc : descriptors) {
                Tensor* slot = resolve_weight_slot(desc.name, config, weights);
                if (!slot) continue;

                file.seekg(static_cast<std::streamoff>(desc.data_offset), std::ios::beg);
                Tensor cpu_tensor = Tensor::empty(desc.shape, desc.dtype, Device::CPU);
                if (!file.read(static_cast<char*>(cpu_tensor.data_ptr()),
                               static_cast<std::streamsize>(desc.data_bytes))) {
                    throw std::runtime_error("Failed reading tensor payload: " + desc.name);
                }
                *slot = std::move(cpu_tensor);
            }
        }
    } else {
        // Legacy INFT v1 sequential FP32 reader
        std::unique_ptr<PinnedUploadContext> uploader;
        if (target_device == Device::CUDA) {
            uploader = std::make_unique<PinnedUploadContext>(0);
        }

        for (uint32_t t = 0; t < tensor_count; t++) {
            int32_t name_len = 0;
            read_exact(file, &name_len);
            if (name_len <= 0 || name_len > 4096) {
                throw std::runtime_error("Invalid tensor name length in v1 checkpoint");
            }
            std::string name(name_len, '\0');
            if (!file.read(&name[0], name_len)) {
                throw std::runtime_error("Failed reading tensor name");
            }

            int32_t num_dims = 0;
            read_exact(file, &num_dims);
            if (num_dims <= 0 || num_dims > 8) {
                throw std::runtime_error("Invalid tensor ndims in v1 checkpoint");
            }

            std::vector<int> shape(num_dims);
            int64_t expected_elements = 1;
            for (int i = 0; i < num_dims; i++) {
                int32_t dim = 0;
                read_exact(file, &dim);
                if (dim <= 0) {
                    throw std::runtime_error("Invalid non-positive tensor dimension");
                }
                shape[i] = dim;
                expected_elements *= dim;
            }

            int64_t num_elements = 0;
            read_exact(file, &num_elements);
            if (num_elements != expected_elements) {
                throw std::runtime_error("Tensor element count mismatch in v1 checkpoint: " + name);
            }

            size_t data_bytes = static_cast<size_t>(num_elements) * sizeof(float);
            Tensor* slot = resolve_weight_slot(name, config, weights);
            if (!slot) {
                file.seekg(static_cast<std::streamoff>(data_bytes), std::ios::cur);
                if (!file.good()) {
                    throw std::runtime_error("Failed skipping unrecognized tensor: " + name);
                }
                continue;
            }

            if (target_device == Device::CUDA) {
                void* host_buf = uploader->acquire_staging(data_bytes);
                if (!file.read(static_cast<char*>(host_buf), static_cast<std::streamsize>(data_bytes))) {
                    throw std::runtime_error("Failed reading v1 tensor payload: " + name);
                }
                Tensor gpu_tensor = Tensor::empty(shape, DType::FP32, Device::CUDA);
                uploader->submit_and_advance(gpu_tensor.data_ptr(), data_bytes);
                *slot = std::move(gpu_tensor);
            } else {
                Tensor cpu_tensor = Tensor::empty(shape, DType::FP32, Device::CPU);
                if (!file.read(static_cast<char*>(cpu_tensor.data_ptr()),
                               static_cast<std::streamsize>(data_bytes))) {
                    throw std::runtime_error("Failed reading v1 tensor payload: " + name);
                }
                *slot = std::move(cpu_tensor);
            }
        }
        if (uploader) {
            uploader->sync();
        }
    }

    if (!weights.lm_head.is_valid() && weights.embedding.is_valid()) {
        weights.lm_head = weights.embedding.alias();
    }
}
