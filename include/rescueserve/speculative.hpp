#pragma once

#include "rescueserve/block_manager.hpp"
#include "rescueserve/config.hpp"
#include "rescueserve/kv_cache.hpp"
#include "rescueserve/model.hpp"
#include <cstdint>
#include <random>
#include <vector>

namespace rescueserve {

struct SpeculativeStats {
    uint64_t total_draft_tokens = 0;
    uint64_t total_accepted_tokens = 0;
    uint64_t total_steps = 0;
    uint64_t total_emitted_tokens = 0;

    double acceptance_rate() const noexcept {
        if (total_draft_tokens == 0) return 0.0;
        return static_cast<double>(total_accepted_tokens) / static_cast<double>(total_draft_tokens);
    }
    double mean_tokens_per_step() const noexcept {
        if (total_steps == 0) return 0.0;
        return static_cast<double>(total_emitted_tokens) / static_cast<double>(total_steps);
    }
};

// Speculative decoding (Leviathan et al., 2023):
// Pairs a fast draft model (q) with a larger target verifier model (p).
// Guarantees exact distribution equivalence to sampling directly from p(x) via
// rejection sampling (accept with min(1, p(x)/q(x)), otherwise sample from norm(max(0, p - q))).
class SpeculativeDecoder {
public:
    SpeculativeDecoder(
        const TransformerModel& target_model,
        const TransformerModel& draft_model,
        uint32_t gamma = 4,
        uint64_t seed = 42);

    // Executes one speculative decode step for a sequence whose KV caches are synced up to `cur_pos`.
    // Returns 1 to (gamma + 1) verified tokens drawn from the exact target distribution.
    std::vector<int32_t> step(
        int32_t last_token_id,
        uint32_t cur_pos,
        const SamplingParams& params,
        KVCachePool& target_kv,
        std::span<const uint32_t> target_block_table,
        KVCachePool& draft_kv,
        std::span<const uint32_t> draft_block_table);

    const SpeculativeStats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = {}; }

private:
    std::vector<float> logits_to_probs(std::span<const float> logits, const SamplingParams& params) const;
    int32_t sample_from_probs(std::span<const float> probs);

    const TransformerModel& target_;
    const TransformerModel& draft_;
    uint32_t gamma_;
    std::mt19937_64 rng_;
    SpeculativeStats stats_{};
};

} // namespace rescueserve
