#include "kernels.h"

template <typename T>
__global__ void embedding_lookup_kernel_impl(T* output, const T* table, int token_id, int hidden_size) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < hidden_size) {
        output[idx] = table[static_cast<int64_t>(token_id) * hidden_size + idx];
    }
}

template <typename T>
__global__ void embedding_lookup_batch_kernel_impl(T* output, const T* table,
                                                   const int* token_ids, int hidden_size) {
    int t = blockIdx.y;
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < hidden_size) {
        int token_id = token_ids[t];
        output[static_cast<int64_t>(t) * hidden_size + idx] =
            table[static_cast<int64_t>(token_id) * hidden_size + idx];
    }
}

void launch_embedding_lookup(float* output, const float* table, int token_id, int hidden_size, cudaStream_t stream) {
    int threads = 256;
    int blocks = (hidden_size + threads - 1) / threads;
    embedding_lookup_kernel_impl<float><<<blocks, threads, 0, stream>>>(output, table, token_id, hidden_size);
}

void launch_embedding_lookup_fp16(__half* output, const __half* table, int token_id, int hidden_size, cudaStream_t stream) {
    int threads = 256;
    int blocks = (hidden_size + threads - 1) / threads;
    embedding_lookup_kernel_impl<__half><<<blocks, threads, 0, stream>>>(output, table, token_id, hidden_size);
}

void launch_embedding_lookup_batch(float* output, const float* table,
                                   const int* token_ids, int num_tokens, int hidden_size,
                                   cudaStream_t stream) {
    int threads = 256;
    int blocks_x = (hidden_size + threads - 1) / threads;
    dim3 grid(blocks_x, num_tokens);
    embedding_lookup_batch_kernel_impl<float><<<grid, threads, 0, stream>>>(output, table, token_ids, hidden_size);
}

void launch_embedding_lookup_batch_fp16(__half* output, const __half* table,
                                        const int* token_ids, int num_tokens, int hidden_size,
                                        cudaStream_t stream) {
    int threads = 256;
    int blocks_x = (hidden_size + threads - 1) / threads;
    dim3 grid(blocks_x, num_tokens);
    embedding_lookup_batch_kernel_impl<__half><<<grid, threads, 0, stream>>>(output, table, token_ids, hidden_size);
}
