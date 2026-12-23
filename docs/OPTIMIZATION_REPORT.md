# INFERNT Performance & Architecture Optimization Report

**Target Hardware**: NVIDIA Tesla T4 (16 GB GDDR6, Turing `sm_75`, 320 GB/s theoretical DRAM bandwidth)  
**Target Model**: `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (22 layers, `hidden_size = 2048`, `32` Q heads, `4` KV heads, `intermediate_size = 5632`, `vocab_size = 32000`)

---

## 1. Executive Summary: Before vs. After

| Metric | v1 Baseline (`FP32`, Sequential) | v2 Optimized (`FP16` + Batched Prefill + Vectorized GEMV) | Improvement |
|---|---|---|---|
| **Prefill Speed** | ~44.1 tok/s | **2,048.16 tok/s** (44 tokens in 21.48 ms) | **~46.4× faster** |
| **Time to First Token (TTFT)** | 158.70 ms (7 tokens) | **21.93 ms** (44 tokens) | **7.2× faster** |
| **Decode Speed** | 53.10 tok/s | **111.44 tok/s** (128 tokens in 1,148.55 ms) | **2.10× faster** |
| **Per-Token Latency (TPOT)** | 18.83 ms | **8.97 ms** | **2.10× lower** |
| **End-to-End Speed** | ~46.9 tok/s | **146.95 tok/s** | **3.13× faster** |
| **Effective Decode DRAM BW** | ~224 GB/s (`FP32`, 4.14 GB/tok) | **230.58 GB/s** (`FP16`, 2.07 GB/tok — **72% of T4 320 GB/s peak**) | Half bytes/token |
| **GPU VRAM Used** | ~4.7+ GB (`FP32`) | **2,294.9 MB** (`2,098.2 MB` weights + `44.0 MB` KV cache) | **~2× smaller** |

---

## 2. Detailed Breakdown: Bottleneck → Solution → Approach

### 2.1 Checkpoint Storage & Ingestion (`INFT v1` → `INFT v2`)
* **Files**: `tools/convert_checkpoint.py`, `loader/checkpoint_loader.cpp`, `include/tensor.h`, `src/tensor.cpp`
* **Old Bottleneck**:
  * Stored every weight in `FP32` (~4.4 GB on disk and VRAM) with an interleaved stream layout (`INFT v1`).
  * `CheckpointLoader::load_weights` allocated a fresh `Tensor::zeros` CPU buffer (`malloc` + `memset(0)`), read sequentially, ran a synchronous pageable `cudaMemcpy` per tensor, and freed it.
  * Unrecognized tensors were still allocated on GPU and copied before being discarded; `sscanf("%s")` posed a stack-buffer overflow risk; tied `lm_head` weights were cloned instead of shared.
* **Approach Implemented (`f19fba7`)**:
  * Designed **`INFT v2`**: 16-byte little-endian header + **upfront central tensor directory** (`name`, `DType`, `shape`, `data_offset`, `data_bytes`) + **64-byte aligned payloads** defaulting to **`FP16`** (`~2.1 GB`).
  * Added **double-buffered pinned host staging** (`cudaMallocHost` × 2 + `cudaEvent_t` + `cudaMemcpyAsync` stream) to overlap disk reads with PCIe DMA transfers, using `Tensor::empty` (no wasted `memset`) and `Tensor::alias()` for tied embeddings (preserving full `INFT v1` backward compatibility).
  * **Measured Result**: Full 2.1 GB model loads into GPU VRAM in **1,035.56 ms**.

---

### 2.2 Tokenizer (`O(N^2)` Scan → `O(N log N)` Heap Merge)
* **File**: `tokenizer/tokenizer.cpp`
* **Old Bottleneck**:
  * `Tokenizer::encode` greedily matched up to an arbitrary 8-byte window before merging, then rescanned the entire `char_tokens` vector and concatenated `std::string` objects on every BPE merge step ($O(N^2)$).
* **Approach Implemented (`891badf`)**:
  * Split input into UTF-8 codepoints (with `<0xXX>` byte fallback) matching SentencePiece BPE input semantics.
  * Replaced repeated full-vector scans with a **doubly-linked symbol array + `std::priority_queue` max-heap** using a reusable scratch buffer ($O(N \log N)$).
  * **Measured Result**: 44 prompt tokens encode in **0.23 ms**.

---

### 2.3 Runtime Pipeline, Memory Lifecycle & Cold-Start Elimination
* **Files**: `src/kv_cache.cpp`, `architectures/llama/llama_model.cpp`, `include/engine.h`, `src/engine.cpp`, `src/main.cpp`
* **Old Bottleneck**:
  * `LlamaArchitecture::forward` called `hidden_states_.copy_from(...)` before layer 0 and after every layer (**23 D2D `cudaMemcpy` calls per token**).
  * `KVCache::reset()` ran `cudaMemset(0)` over the entire KV cache (88 MB) before every prompt.
  * `InferenceEngine::forward_token` forced `cudaDeviceSynchronize()` + `sample_next_token(0.0f)` on every token—even during prefill—and `generate()` called `sample_next_token()` a **second time** during decode.
  * `cublasLt` lazy initialization ran on the first user prefill call, inflating first-token latency by ~160 ms.
* **Approach Implemented (`c0e054d`, `0d358aa`, `f213261`)**:
  * Replaced all 23 layer D2D copies with **pointer ping-ponging** (`std::swap(cur, nxt)`).
  * Reduced `KVCache::reset()` to `current_seq_len = 0` (attention masks strictly at `pos < seq_len`).
  * Separated `run_forward` / `run_prefill` from `sample_next_token`, switched `dev_out_token_` to `DType::INT32`, and reused `host_logits_`.
  * Added a **warmup pass** in `InferenceEngine::initialize()` and expanded `GenerationStats` to separate `load_ms`, `tokenize_ms`, `prefill_ms`, `ttft_ms`, `decode_ms`, `ms_per_token`, `decode_bandwidth_gb_s`, and VRAM footprint.

---

### 2.4 Prefill Engine (`Sequential M=1` → `Batched Tensor Cores + Online-Softmax Attention`)
* **Files**: `include/cublas_wrapper.h`, `gemm/cublas_wrapper.cu`, `cuda/attention.cu`, `cuda/rope.cu`, `cuda/kv_cache.cu`, `cuda/embedding.cu`, `architectures/llama/*`, `src/engine.cpp`
* **Old Bottleneck**:
  * Prompt evaluation looped `for (pos = 0; pos < prompt_len; pos++)` calling `M = 1` GEMV, streaming all model weights $N_{\text{prompt}}$ separate times (**44.1 tok/s**, **158.70 ms** TTFT for 7 tokens).
* **Approach Implemented (`dcf44f8`, `e218939`)**:
  * Added `run_prefill` / `LlamaArchitecture::forward_batch` (chunked up to 512 tokens) using **`cublasGemmEx`** (`CUDA_R_16F`, `CUBLAS_COMPUTE_32F`, `CUBLAS_GEMM_DEFAULT_TENSOR_OP`) so `Q, K, V, O, Gate, Up, Down` run as parallel 2D Tensor Core matrix multiplications.
  * Added batched `embedding_lookup_batch`, batched `rope_kernel` (`grid.y = batch_size`), and fused batched `kv_cache_append`.
  * Implemented **`causal_attention_batch_kernel_impl`**: a fused **online-softmax causal GQA FlashAttention-style kernel** (4 warps/block cooperating over K tiles in shared memory) requiring **zero** $[N \times N]$ attention score memory.
  * Computed `final_norm` + `lm_head` **only on the last prompt token** (`row = num_tokens - 1`).
  * **Measured Result**: Prefill jumped from **44.1 tok/s → 2,048.16 tok/s** (**~46.4× speedup**), cutting TTFT to **21.93 ms** (surpassing `llama.cpp`'s 24.74 ms T4 reference).

---

### 2.5 Decode Kernels, Memory Coalescing & Vectorized Fused GEMV
* **Files**: `cuda/attention.cu`, `cuda/rmsnorm.cu`, `cuda/softmax.cu`, `cuda/sampling.cu`, `cuda/gemv.cu`
* **Old Bottleneck**:
  * `attention_scores_kernel` mapped `threadIdx.x = pos`, causing **uncoalesced `head_dim`-strided K-cache reads** AND silently truncating context at **`seq_len > 1024`**.
  * `rmsnorm_kernel` used `atomicAdd(&shared_sum, sum_sq)` across all threads in shared memory.
  * On `M = 1` decode, `cublasGemmEx` padded Tensor Core tiles (`16×16`) and paid `cublasLt` dispatch overhead across 155 GEMM calls/token, while `gate_proj`, `up_proj`, and `silu_mul` ran as 3 separate kernels with intermediate VRAM roundtrips.
* **Approach Implemented (`dcf44f8`, `88a61f2`)**:
  * **Coalesced GQA Attention Scores**: Mapped **1 warp (32 threads) per `(q_head, pos)`** cooperating along `head_dim` with `__shfl_down_sync` reduction — 100% coalesced K-cache reads and unlimited `seq_len`.
  * **Warp-Shuffle Reductions**: Replaced `atomicAdd` in `rmsnorm` and final-warp barriers in `softmax` / `argmax` with `__shfl_down_sync`.
  * **128-bit Vectorized Decode GEMV (`cuda/gemv.cu`)**: Built `Half8` (`uint4`, 8 × `__half` per `LDG.E.128` instruction) warp-per-row FP16 GEMV with FP32 FMA accumulation.
  * **Fused Decode Projections**: Combined `Q + K + V` into `launch_gemv_qkv_fp16` (3→1 launch) and `Gate + Up + SiLU*Mul` into `launch_gemv_gate_up_silu_fp16` (3→1 launch, reading input `x` once and eliminating `gate_`/`up_` global memory traffic).
  * **Measured Result**: Decode improved from **53.10 tok/s → 111.44 tok/s** (**8.97 ms/tok**), achieving **230.58 GB/s** effective DRAM bandwidth (**72% of T4 hardware peak**).

---

## 3. Remaining Optimization Headroom

1. **Shared-Memory Input Caching + Multi-Row Warps in `gemv.cu`**: Loading `x` into `__shared__` memory per block and processing 2–4 output rows per warp reduces L1 pressure and narrows the remaining gap from 230.6 GB/s toward ~280 GB/s (~135+ tok/s).
2. **FlashDecoding (Split-K Attention Values)**: Parallelizing `attention_values` across sequence tiles improves SM occupancy at long contexts (`seq_len >= 1024`).
3. **INT8 / INT4 Weight Quantization**: Breaking past the FP16 memory-bandwidth wall (~138–150 tok/s on T4) by halving/quartering bytes streamed per weight (`0.5–1.1 GB/token`).
