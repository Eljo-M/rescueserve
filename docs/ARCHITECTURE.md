# RescueServe Architecture Deep Dive

## 1. Memory Layout & PagedAttention Indirection

Traditional contiguous KV caches pre-allocate `[max_batch_size, max_seq_len, num_kv_heads, head_dim]`, wasting 60–80% of VRAM on internal fragmentation when serving bursty disaster-response queries of varying lengths.

RescueServe allocates a flat physical block pool indexed by:
```
slot = (((layer * num_blocks + physical_block_id) * block_size + block_offset) * num_kv_heads + kv_head)
```
Each active sequence maintains a compact `block_table: vector<uint32_t>` mapping `logical_block = token_pos / block_size` to `physical_block_id`. During attention, both the C++20 AVX2 kernel (`src/paged_attention.cpp`), CUDA warp kernel (`csrc/cuda/paged_attention.cu`), and OpenAI Triton kernel (`python/rescueserve/kernels/triton_paged_attention.py`) traverse `block_table` in a single online-softmax pass:

$$m_{\text{new}} = \max(m, s_t), \quad \alpha = e^{m - m_{\text{new}}}, \quad p_t = e^{s_t - m_{\text{new}}}, \quad l \leftarrow l \cdot \alpha + p_t, \quad O \leftarrow O \cdot \alpha + p_t V_t$$

## 2. Fused Quantized Dot-Product Formulation

For asymmetric per-group INT4 quantization over group $g$ of size $G \in \{32, 64\}$:

$$k_i \approx z_g + s_g \cdot q_i, \quad q_i \in \{0, \dots, 15\}$$

Rather than allocating a temporary dequantized FP32 buffer, RescueServe factors the query-key inner product per group:

$$\sum_{i \in g} Q_i k_i = z_g \left(\sum_{i \in g} Q_i\right) + s_g \left(\sum_{i \in g} Q_i q_i\right)$$

This reduces register pressure and memory traffic while preserving `0.996+` cosine similarity retention at `3.20×` compression over FP16.

## 3. Priority-Aware Continuous Batching

Each scheduler iteration (`ContinuousBatchScheduler::schedule_step`) packs:
1. Active running sequences sorted by `(priority DESC, arrival ASC)` — where `CRITICAL` (acute medical triage) always precedes `URGENT` (disaster logistics) and `ROUTINE` (clinic reference).
2. If physical KV blocks are exhausted during decode growth, the lowest-priority tail sequence is preempted, its physical blocks are freed, and it is re-queued in `waiting_` for recomputation once memory frees up.
3. Remaining token budget (`max_batch_tokens`) admits waiting prompts via chunked prefill, reusing cached prefix blocks whenever the chained FNV-1a hash matches an existing 16-token page.
