#pragma once

#include "rescueserve/block_manager.hpp"
#include "rescueserve/config.hpp"
#include "rescueserve/kv_cache.hpp"
#include "rescueserve/model.hpp"
#include "rescueserve/scheduler.hpp"
#include "rescueserve/speculative.hpp"
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

namespace rescueserve {

struct GenerationResult {
    uint64_t seq_id = 0;
    std::vector<int32_t> prompt_tokens;
    std::vector<int32_t> output_tokens;
    double ttft_ms = 0.0;
    double total_latency_ms = 0.0;
    double decode_tokens_per_sec = 0.0;
};

struct EngineMetrics {
    uint64_t total_steps = 0;
    uint64_t total_prefill_tokens = 0;
    uint64_t total_decode_tokens = 0;
    size_t kv_cache_bytes = 0;
    size_t kv_cache_fp16_equiv_bytes = 0;
    double kv_compression_ratio = 1.0;
    BlockManagerStats block_stats{};
    SpeculativeStats speculative_stats{};
};

// High-level RescueServe offline inference engine combining:
// - Continuous iteration-level batching (priority-aware for emergency triage)
// - Block-table PagedAttention with Copy-on-Write & prefix caching
// - INT4 / FP8_E4M3 / FP16 KV-cache compression
// - Optional speculative decoding with a smaller draft model
class RescueServeEngine {
public:
    RescueServeEngine(
        const ModelConfig& model_cfg,
        const EngineConfig& engine_cfg,
        const ModelConfig* draft_cfg = nullptr);

    uint64_t submit_request(
        std::vector<int32_t> prompt_tokens,
        SamplingParams sampling = {},
        RequestPriority priority = RequestPriority::ROUTINE);

    // Executes one scheduler iteration across all active batched sequences
    uint32_t step();

    // Runs until all submitted requests complete and returns their results
    std::vector<GenerationResult> run_to_completion();

    // Convenience single-request speculative generation
    GenerationResult generate_speculative(
        std::vector<int32_t> prompt_tokens,
        SamplingParams sampling = {});

    EngineMetrics metrics() const noexcept;
    const TransformerModel& model() const noexcept { return model_; }
    const KVCachePool& kv_cache() const noexcept { return kv_cache_; }

private:
    int32_t sample_token(std::span<const float> logits, const SamplingParams& params);

    ModelConfig model_cfg_;
    EngineConfig engine_cfg_;
    TransformerModel model_;
    BlockTableManager block_mgr_;
    KVCachePool kv_cache_;
    ContinuousBatchScheduler scheduler_;

    std::unique_ptr<TransformerModel> draft_model_;
    std::unique_ptr<BlockTableManager> draft_block_mgr_;
    std::unique_ptr<KVCachePool> draft_kv_cache_;
    std::unique_ptr<SpeculativeDecoder> speculative_decoder_;

    std::mt19937_64 rng_;
    uint64_t total_steps_ = 0;
    uint64_t total_prefill_tokens_ = 0;
    uint64_t total_decode_tokens_ = 0;
};

} // namespace rescueserve
