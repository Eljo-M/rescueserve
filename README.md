# RescueServe: Offline Low-VRAM Inference Engine for Disaster & Rural Response

[![CI](https://github.com/Eljo-M/rescueserve/actions/workflows/ci.yml/badge.svg)](https://github.com/Eljo-M/rescueserve/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

During hurricanes, earthquakes, grid blackouts, or in disconnected rural clinics, cloud inference APIs go dark. **RescueServe** is a from-scratch **C++20 + CUDA / OpenAI Triton** LLM inference engine designed to serve quantized 1B–3B medical triage and disaster-logistics reasoning models completely offline on ordinary 6–8 GB consumer laptops.

---

## Core Systems Architecture

RescueServe implements the four load-bearing subsystems of modern high-throughput LLM serving without external inference frameworks:

1. **Block-Table PagedAttention (`include/rescueserve/block_manager.hpp`, `src/paged_attention.cpp`, `csrc/cuda/paged_attention.cu`, `python/rescueserve/kernels/triton_paged_attention.py`)**
   - Physical KV-cache memory is partitioned into fixed 16-token pages managed via per-sequence logical-to-physical block tables.
   - Supports **Copy-on-Write (CoW)** block forking and **chained FNV-1a prefix caching** so shared offline medical-triage system prompts are computed once and reused across concurrent responders.
   - Single-pass **online softmax** (Milakov & Gimelshein recurrence) avoids materializing $O(\text{context\_len})$ score buffers.
2. **INT4 & FP8 (E4M3fn) KV-Cache Compression (`include/rescueserve/quant.hpp`, `src/quant.cpp`, `src/kv_cache.cpp`, `csrc/cuda/kv_quant_kernels.cu`)**
   - **FP8 E4M3fn**: IEEE-style 1-4-3 format (bias 7, max 448.0, no inf) with per-group scaling and a branchless 256-entry LUT for CPU decode.
   - **Asymmetric INT4**: 2 nibbles packed per byte with per-group `(scale, zero)` metadata and fused dot-product / AXPY accumulation (`dot(q, z + s*k_q) = z * sum(q) + s * dot(q, k_q)`) to avoid intermediate dequantization buffers.
3. **Priority-Aware Continuous Iteration-Level Batching (`include/rescueserve/scheduler.hpp`, `src/scheduler.cpp`)**
   - Combines active decode sequences and chunked prefills within a per-iteration token budget (`max_batch_tokens`).
   - Enforces three field-response priority tiers (`CRITICAL` > `URGENT` > `ROUTINE`) with automatic KV-block preemption of lower-priority sequences under VRAM pressure.
4. **Speculative Decoding (`include/rescueserve/speculative.hpp`, `src/speculative.cpp`)**
   - Pairs a lightweight draft model ($q$) with a larger target verifier ($p$) using Leviathan et al. modified rejection sampling ($\min(1, p(x)/q(x))$ acceptance + normalized $\max(0, p - q)$ residual sampling), preserving exact target distribution equivalence.

---

## Measured Results & Roofline Analysis

All host measurements below were captured live on the compiled C++20 (`-O3 -mavx2 -mfma -std=c++20`) engine via `benchmarks/roofline_and_cpu_bench.py` (`benchmarks/results_cpu_host.json`). GPU roofline curves plot analytical hardware ceilings for consumer 6–8 GB laptop GPUs (RTX 3060 Laptop 6GB, RTX 4060 Laptop 8GB); head-to-head CUDA runs against `vLLM` and `llama.cpp` are automated in `benchmarks/run_gpu_benchmarks.py`.

### 1. Roofline Profile & Host Throughput

![RescueServe Roofline and Host Throughput](docs/figures/roofline_profile.png)

### 2. INT4 / FP8 KV-Cache Compression vs. Accuracy Retention

Measured on post-RoPE KV tensors (`[64, 8, 128]`, Llama-3 head geometry) using the C++20 `KVCachePool` codecs:

| KV-Cache Format | Group Size | Compression vs. FP16 | Cosine Similarity | MSE | Rel. L2 Error |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FP16** | 32 | 1.00× | 0.999998 | 0.000000 | 0.00021 |
| **FP8 E4M3fn** | 32 | 1.78× | 0.999713 | 0.000366 | 0.02397 |
| **FP8 E4M3fn** | 64 | 1.88× | 0.999693 | 0.000397 | 0.02494 |
| **INT4 Asymmetric** | 32 | 2.67× | 0.996960 | 0.003907 | 0.07827 |
| **INT4 Asymmetric** | 64 | **3.20×** | **0.996053** | 0.005074 | 0.08919 |

![KV-Cache Compression Ablation](docs/figures/kv_compression_ablation.png)

For a Llama-3.2-3B deployment serving 8 concurrent responders at 8,192-token context, FP16 KV cache alone requires **7.00 GiB** (OOM on 6 GB and 8 GB laptops once 1.8 GiB of INT4 weights are loaded). INT4 (`g=64`) compresses KV VRAM to **2.19 GiB**, keeping total peak VRAM comfortably inside a 6 GB laptop envelope.

### 3. Continuous Batching, Triage Priority TTFT & Prefix Caching

Measured on the C++20 engine with a pre-warmed 32-token shared system prompt (2 physical 16-token blocks) and a `CRITICAL` medical triage request submitted at the tail of each batch:

| Batch Size | Total Throughput (tok/s) | `CRITICAL` TTFT (ms) | `ROUTINE` Mean TTFT (ms) | Priority TTFT Speedup | Prefix-Cache Block Hits |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 6,421 | 5.27 | 5.27 | 1.00× | 2 |
| 2 | 6,250 | 5.55 | 10.90 | 1.96× | 4 |
| 4 | 6,481 | 5.19 | 15.66 | 3.02× | 8 |
| 8 | 6,213 | 5.60 | 27.37 | 4.89× | 16 |
| 12 | 6,335 | **5.39** | **38.61** | **7.16×** | **24** |

![Continuous Batching and Disaster Triage Scheduling](docs/figures/batching_and_triage.png)

---

## Quickstart (Build, Test, Serve)

### 1. Build C++20 Core & Python Bindings
```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```
To enable CUDA kernel compilation on an NVIDIA machine:
```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRESCUESERVE_ENABLE_CUDA=ON
cmake --build build -j
```

### 2. Run C++20 & Python Test Suites
```bash
ctest --test-dir build --output-on-failure -V
PYTHONPATH=python pytest -v tests/python/
```

### 3. Run Local Offline Server (OpenAI-Compatible API)
```bash
PYTHONPATH=python python3 -m rescueserve.cli serve --host 127.0.0.1 --port 8000 --kv-dtype INT4
```
Querying `/v1/chat/completions` automatically classifies field requests into `CRITICAL`, `URGENT`, or `ROUTINE` priority tiers and exposes live KV-compression and speculative telemetry at `/v1/metrics`.

### 4. CUDA/Triton Parity & GPU Benchmarks (vLLM / llama.cpp)
```bash
# Strict numerical parity check (max abs error, cosine similarity, effective GB/s)
PYTHONPATH=python python3 -m rescueserve.kernels.validate_cuda --num-seqs 8 --context-len 512

# Head-to-head GPU comparison against vLLM and llama.cpp
PYTHONPATH=python python3 benchmarks/run_gpu_benchmarks.py \
  --model meta-llama/Llama-3.2-1B-Instruct \
  --engines rescueserve vllm llama.cpp \
  --batch-sizes 1 4 8
```

---

## Engineering Post-Mortem (Lessons Learned)

1. **Speculative Decoding Draft KV-Cache Off-by-One Desync**: On the first integration test pairing an identical draft and target model under greedy decoding, output tokens matched bit-for-bit yet acceptance rate collapsed to `20.8%` after the first step. Root cause: when all $\gamma$ draft tokens were accepted and the target emitted its $(\gamma+1)$-th bonus token, the target KV cache had populated slot `cur_pos + gamma` (for `draft_tokens[gamma - 1]`) while the draft KV cache had only run through `cur_pos + gamma - 1`. Advancing the draft KV cache by one synchronization forward pass on full acceptance restored `100.0%` acceptance and `5.0 tok/step` at $\gamma=4$.
2. **Metadata Overhead at Small Head Dimensions**: Storing FP32 `(scale, zero)` metadata per quantization group yields `3.20×` compression on Llama-3's `head_dim=128, g=64`, but drops to `2.00×` on toy `head_dim=16` configs where 8 bytes of metadata equals 8 bytes of packed nibbles. Moving scale/zero storage to FP16 on GPU cuts metadata overhead by another 50%.

---

## Repository Layout

```
├── CMakeLists.txt                       # C++20 + optional CUDA + pybind11 + CTest build
├── include/rescueserve/                 # C++20 headers (quant, block_manager, kv_cache, paged_attention, scheduler, model, speculative, engine)
├── src/                                 # C++20 AVX2/FMA implementations + pybind11 bindings
├── csrc/cuda/                           # CUDA PagedAttention v1, fused INT4 KV cache, RMSNorm & SwiGLU kernels
├── python/rescueserve/
│   ├── kernels/                         # OpenAI Triton PagedAttention + INT4 KV kernels + validate_cuda.py
│   ├── tokenizer.py                     # Zero-network deterministic byte tokenizer
│   ├── triage.py                        # Offline medical/logistics triage priority router
│   ├── server.py                        # Air-gapped OpenAI-compatible FastAPI server
│   └── cli.py                           # CLI entrypoint
├── tests/                               # C++20 (CTest) + Python (pytest) test suites
├── benchmarks/                          # Live CPU/Roofline benchmark suite + CUDA vLLM/llama.cpp harness
└── docs/                                # Architecture notes & generated benchmark plots
```

## License

MIT License — see [LICENSE](LICENSE).
