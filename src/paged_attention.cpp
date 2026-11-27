#include "rescueserve/paged_attention.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace rescueserve {

void paged_attention_decode_token(
    const ModelConfig& cfg,
    const KVCachePool& kv_cache,
    uint32_t layer_idx,
    std::span<const float> query,
    std::span<const uint32_t> block_table,
    uint32_t context_len,
    std::span<float> output) {
    const uint32_t num_q_heads = cfg.num_attention_heads;
    const uint32_t head_dim = cfg.head_dim();
    const uint32_t gqa_group = cfg.gqa_group_size();
    const uint32_t block_size = kv_cache.block_size();
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::fill(output.begin(), output.end(), 0.0f);
    if (context_len == 0) return;

    const uint32_t num_logical_blocks = (context_len + block_size - 1) / block_size;

    for (uint32_t qh = 0; qh < num_q_heads; ++qh) {
        const uint32_t kvh = qh / gqa_group;
        const auto q_head = query.subspan(static_cast<size_t>(qh) * head_dim, head_dim);
        auto out_head = output.subspan(static_cast<size_t>(qh) * head_dim, head_dim);

        // Single-pass online softmax (Milakov & Gimelshein / FlashAttention recurrence)
        // Avoids materializing O(context_len) attention scores in memory.
        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;

        for (uint32_t lb = 0; lb < num_logical_blocks; ++lb) {
            const uint32_t phys_block = block_table[lb];
            const uint32_t tokens_in_block = std::min(block_size, context_len - lb * block_size);

            for (uint32_t off = 0; off < tokens_in_block; ++off) {
                const float score = kv_cache.dot_query_key(
                    layer_idx, phys_block, off, kvh, q_head) * inv_sqrt_d;

                const float m_new = std::max(m, score);
                const float rescale = (l > 0.0f) ? std::exp(m - m_new) : 0.0f;
                const float exp_score = std::exp(score - m_new);

                if (l > 0.0f && rescale != 1.0f) {
                    for (uint32_t d = 0; d < head_dim; ++d) {
                        out_head[d] *= rescale;
                    }
                }
                kv_cache.accumulate_weighted_value(
                    layer_idx, phys_block, off, kvh, exp_score, out_head);

                l = l * rescale + exp_score;
                m = m_new;
            }
        }

        if (l > 0.0f) {
            const float inv_l = 1.0f / l;
            for (uint32_t d = 0; d < head_dim; ++d) {
                out_head[d] *= inv_l;
            }
        }
    }
}

} // namespace rescueserve
