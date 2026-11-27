#include "rescueserve/engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace rescueserve {

RescueServeEngine::RescueServeEngine(
    const ModelConfig& model_cfg,
    const EngineConfig& engine_cfg,
    const ModelConfig* draft_cfg)
    : model_cfg_(model_cfg),
      engine_cfg_(engine_cfg),
      model_(model_cfg, engine_cfg.seed),
      block_mgr_(engine_cfg.num_gpu_blocks, engine_cfg.block_size, engine_cfg.enable_prefix_caching),
      kv_cache_(model_cfg, engine_cfg),
      scheduler_(engine_cfg, block_mgr_),
      rng_(engine_cfg.seed) {
    if (draft_cfg != nullptr) {
        draft_model_ = std::make_unique<TransformerModel>(*draft_cfg, engine_cfg.seed);
        draft_block_mgr_ = std::make_unique<BlockTableManager>(
            engine_cfg.num_gpu_blocks, engine_cfg.block_size, false);
        draft_kv_cache_ = std::make_unique<KVCachePool>(*draft_cfg, engine_cfg);
        speculative_decoder_ = std::make_unique<SpeculativeDecoder>(
            model_, *draft_model_, engine_cfg.speculative_k, engine_cfg.seed);
    }
}

uint64_t RescueServeEngine::submit_request(
    std::vector<int32_t> prompt_tokens,
    SamplingParams sampling,
    RequestPriority priority) {
    return scheduler_.add_request(std::move(prompt_tokens), sampling, priority);
}

int32_t RescueServeEngine::sample_token(
    std::span<const float> logits, const SamplingParams& params) {
    const size_t v = logits.size();
    if (params.temperature <= 1e-6f) {
        auto it = std::max_element(logits.begin(), logits.end());
        return static_cast<int32_t>(std::distance(logits.begin(), it));
    }

    std::vector<std::pair<float, int32_t>> scored(v);
    for (size_t i = 0; i < v; ++i) {
        scored[i] = {logits[i] / params.temperature, static_cast<int32_t>(i)};
    }

    size_t k = (params.top_k > 0 && params.top_k < v) ? params.top_k : v;
    if (k < v) {
        std::partial_sort(scored.begin(), scored.begin() + static_cast<ptrdiff_t>(k), scored.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        scored.resize(k);
    } else if (params.top_p < 1.0f) {
        std::sort(scored.begin(), scored.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
    }

    const float max_l = scored[0].first;
    std::vector<double> probs(scored.size());
    double sum = 0.0;
    for (size_t i = 0; i < scored.size(); ++i) {
        probs[i] = std::exp(static_cast<double>(scored[i].first - max_l));
        sum += probs[i];
    }
    for (double& p : probs) p /= sum;

    if (params.top_p < 1.0f) {
        double cdf = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cdf += probs[i];
            keep = i + 1;
            if (cdf >= params.top_p) break;
        }
        probs.resize(keep);
        double new_sum = std::accumulate(probs.begin(), probs.end(), 0.0);
        for (double& p : probs) p /= new_sum;
    }

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const double r = u01(rng_);
    double cdf = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        cdf += probs[i];
        if (r <= cdf) return scored[i].second;
    }
    return scored.back().second;
}

uint32_t RescueServeEngine::step() {
    auto batch = scheduler_.schedule_step();
    if (batch.seq_ids.empty()) return 0;

    total_steps_ += 1;
    std::vector<float> logits(model_cfg_.vocab_size);

    for (size_t idx = 0; idx < batch.seq_ids.size(); ++idx) {
        const uint64_t seq_id = batch.seq_ids[idx];
        const uint32_t n_toks = batch.num_tokens_per_seq[idx];
        auto& seq = scheduler_.get_sequence(seq_id);

        // Copy-on-Write protection if tail physical block is shared
        if (auto cow = block_mgr_.ensure_writable_tail(seq_id); cow.has_value()) {
            kv_cache_.copy_block(cow->first, cow->second);
        }

        const auto& block_table = block_mgr_.get_block_table(seq_id);

        for (uint32_t t = 0; t < n_toks; ++t) {
            const uint32_t pos = seq.num_computed_tokens;
            int32_t token_id = 0;
            if (pos < seq.prompt_tokens.size()) {
                token_id = seq.prompt_tokens[pos];
                total_prefill_tokens_ += 1;
            } else {
                const size_t out_idx = pos - seq.prompt_tokens.size();
                token_id = seq.output_tokens[out_idx];
                total_decode_tokens_ += 1;
            }

            model_.forward_token(token_id, pos, kv_cache_, block_table, logits);
            seq.num_computed_tokens += 1;
        }

        // If we've finished prefilling the prompt (or completed a decode token), sample next token
        if (seq.num_computed_tokens == seq.total_len()) {
            int32_t next_tok = sample_token(logits, seq.sampling);
            scheduler_.record_generated_token(seq_id, next_tok);
        }
    }

    return batch.total_tokens;
}

std::vector<GenerationResult> RescueServeEngine::run_to_completion() {
    std::vector<uint64_t> tracked_ids;
    // Step until all requests complete
    while (scheduler_.has_unfinished()) {
        step();
    }

    std::vector<GenerationResult> results;
    for (uint64_t id = 1;; ++id) {
        try {
            const auto& seq = scheduler_.get_sequence(id);
            GenerationResult res{};
            res.seq_id = seq.seq_id;
            res.prompt_tokens = seq.prompt_tokens;
            res.output_tokens = seq.output_tokens;
            res.ttft_ms = seq.ttft_ms();
            res.total_latency_ms = seq.total_latency_ms();
            if (res.total_latency_ms > 0.0 && !res.output_tokens.empty()) {
                res.decode_tokens_per_sec =
                    static_cast<double>(res.output_tokens.size()) / (res.total_latency_ms / 1000.0);
            }
            results.push_back(std::move(res));
        } catch (const std::out_of_range&) {
            break;
        }
    }
    return results;
}

GenerationResult RescueServeEngine::generate_speculative(
    std::vector<int32_t> prompt_tokens, SamplingParams sampling) {
    if (!speculative_decoder_ || !draft_model_) {
        throw std::runtime_error("Speculative decoding requested without a draft model configured");
    }
    if (prompt_tokens.empty()) {
        throw std::invalid_argument("Prompt tokens must not be empty");
    }

    const auto t_start = std::chrono::steady_clock::now();
    const uint64_t seq_id = 900000ULL + total_steps_;
    const uint32_t max_total =
        static_cast<uint32_t>(prompt_tokens.size()) + sampling.max_new_tokens + engine_cfg_.speculative_k + 2;

    if (!block_mgr_.allocate_sequence(seq_id, prompt_tokens) ||
        !block_mgr_.append_slots(seq_id, max_total) ||
        !draft_block_mgr_->allocate_sequence(seq_id, prompt_tokens) ||
        !draft_block_mgr_->append_slots(seq_id, max_total)) {
        block_mgr_.free_sequence(seq_id);
        draft_block_mgr_->free_sequence(seq_id);
        throw std::runtime_error("Insufficient KV blocks for speculative generation");
    }

    const auto& target_bt = block_mgr_.get_block_table(seq_id);
    const auto& draft_bt = draft_block_mgr_->get_block_table(seq_id);
    std::vector<float> logits(model_cfg_.vocab_size);

    // Prefill prompt[0 .. len-2] on both target and draft models
    for (uint32_t pos = 0; pos + 1 < prompt_tokens.size(); ++pos) {
        model_.forward_token(prompt_tokens[pos], pos, kv_cache_, target_bt, logits);
        draft_model_->forward_token(prompt_tokens[pos], pos, *draft_kv_cache_, draft_bt, logits);
    }

    uint32_t cur_pos = static_cast<uint32_t>(prompt_tokens.size() - 1);
    int32_t last_tok = prompt_tokens.back();
    std::vector<int32_t> output_tokens;
    bool has_first = false;
    std::chrono::steady_clock::time_point t_first{};

    while (output_tokens.size() < sampling.max_new_tokens) {
        auto emitted = speculative_decoder_->step(
            last_tok, cur_pos, sampling, kv_cache_, target_bt, *draft_kv_cache_, draft_bt);
        if (!has_first) {
            t_first = std::chrono::steady_clock::now();
            has_first = true;
        }
        bool hit_eos = false;
        for (int32_t tok : emitted) {
            output_tokens.push_back(tok);
            last_tok = tok;
            cur_pos += 1;
            if (sampling.eos_token_id >= 0 && tok == sampling.eos_token_id) {
                hit_eos = true;
                break;
            }
            if (output_tokens.size() >= sampling.max_new_tokens) break;
        }
        if (hit_eos) break;
    }

    const auto t_end = std::chrono::steady_clock::now();
    block_mgr_.free_sequence(seq_id);
    draft_block_mgr_->free_sequence(seq_id);

    GenerationResult res{};
    res.seq_id = seq_id;
    res.prompt_tokens = std::move(prompt_tokens);
    res.output_tokens = std::move(output_tokens);
    res.ttft_ms = std::chrono::duration<double, std::milli>(t_first - t_start).count();
    res.total_latency_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    if (res.total_latency_ms > 0.0) {
        res.decode_tokens_per_sec =
            static_cast<double>(res.output_tokens.size()) / (res.total_latency_ms / 1000.0);
    }
    return res;
}

EngineMetrics RescueServeEngine::metrics() const noexcept {
    EngineMetrics m{};
    m.total_steps = total_steps_;
    m.total_prefill_tokens = total_prefill_tokens_;
    m.total_decode_tokens = total_decode_tokens_;
    m.kv_cache_bytes = kv_cache_.allocated_bytes();
    m.kv_cache_fp16_equiv_bytes = kv_cache_.fp16_equivalent_bytes();
    m.kv_compression_ratio = kv_cache_.compression_ratio();
    m.block_stats = block_mgr_.stats();
    if (speculative_decoder_) {
        m.speculative_stats = speculative_decoder_->stats();
    }
    return m;
}

} // namespace rescueserve
