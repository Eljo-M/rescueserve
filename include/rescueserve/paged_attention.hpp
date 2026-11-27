#pragma once

#include "rescueserve/config.hpp"
#include "rescueserve/kv_cache.hpp"
#include <cstdint>
#include <span>

namespace rescueserve {

// Block-table PagedAttention (online softmax, GQA-aware, on-the-fly INT4/FP8 dequantization).
// Computes attention output for a single query token at `context_len` (1-indexed, inclusive of current token)
// attending over all tokens [0, context_len - 1] stored across non-contiguous physical blocks in `block_table`.
void paged_attention_decode_token(
    const ModelConfig& cfg,
    const KVCachePool& kv_cache,
    uint32_t layer_idx,
    std::span<const float> query,          // [num_attention_heads * head_dim]
    std::span<const uint32_t> block_table, // logical_block_idx -> physical_block_id
    uint32_t context_len,
    std::span<float> output                // [num_attention_heads * head_dim]
);

} // namespace rescueserve
