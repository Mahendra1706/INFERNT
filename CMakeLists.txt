cmake_minimum_required(VERSION 3.18)
project(infernt LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 70 75 80 89 CACHE STRING "CUDA architectures to compile for")

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# Find CUDA toolkit (provides include paths + library targets for g++)
find_package(CUDAToolkit REQUIRED)

include_directories(${CMAKE_SOURCE_DIR}/include)

add_executable(infernt
    src/main.cpp
    src/engine.cpp
    src/tensor.cpp
    src/config.cpp
    src/kv_cache.cpp
    tokenizer/tokenizer.cpp
    loader/checkpoint_loader.cpp
    src/cuda_init.cu
    gemm/cublas_wrapper.cu
    cuda/rmsnorm.cu
    cuda/residual.cu
    cuda/rope.cu
    cuda/softmax.cu
    cuda/kv_cache.cu
    cuda/attention.cu
    cuda/activation.cu
    cuda/embedding.cu
    cuda/sampling.cu
    cuda/gemv.cu
    architectures/llama/llama_model.cpp
    architectures/llama/llama_layer.cpp
)

target_link_libraries(infernt
    CUDA::cudart
    CUDA::cublas
)

