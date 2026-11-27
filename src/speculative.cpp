#include "rescueserve/speculative.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace rescueserve {

SpeculativeDecoder::SpeculativeDecoder(
    const TransformerModel& target_model,
    const TransformerModel& draft_model,
    uint32_t gamma,
    uint64_t seed)
    : target_(target_model),
      draft_(draft_model),
      gamma_(gamma),
      rng_(seed) {}

std::vector<float> SpeculativeDecoder::logits_to_probs(
    std::span<const float> logits, const SamplingParams& params) const {
    const size_t v = logits.size();
    std::vector<float> probs(v, 0.0f);

    if (params.temperature <= 1e-6f) {
        // Greedy one-hot distribution
        auto max_it = std::max_element(logits.begin(), logits.end());
        probs[static_cast<size_t>(std::distance(logits.begin(), max_it))] = 1.0f;
        return probs;
    }

    const float inv_t = 1.0f / params.temperature;
    const float max_l = *std::max_element(logits.begin(), logits.end());
    double sum = 0.0;
    for (size_t i = 0; i < v; ++i) {
        const float p = std::exp((logits[i] - max_l) * inv_t);
        probs[i] = p;
        sum += p;
    }
    const float inv_sum = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 1.0f;
    for (float& p : probs) p *= inv_sum;
    return probs;
}

int32_t SpeculativeDecoder::sample_from_probs(std::span<const float> probs) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const double r = u01(rng_);
    double cdf = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        cdf += probs[i];
        if (r <= cdf) {
            return static_cast<int32_t>(i);
        }
    }
    return static_cast<int32_t>(probs.size() - 1);
}

std::vector<int32_t> SpeculativeDecoder::step(
    int32_t last_token_id,
    uint32_t cur_pos,
    const SamplingParams& params,
    KVCachePool& target_kv,
    std::span<const uint32_t> target_block_table,
    KVCachePool& draft_kv,
    std::span<const uint32_t> draft_block_table) {
    const uint32_t vocab = target_.config().vocab_size;
    std::vector<int32_t> draft_tokens;
    draft_tokens.reserve(gamma_);
    std::vector<std::vector<float>> q_probs;
    q_probs.reserve(gamma_);

    // 1. Draft phase: auto-regressively propose `gamma_` tokens with the lightweight draft model
    std::vector<float> draft_logits(vocab);
    int32_t curr_tok = last_token_id;
    for (uint32_t k = 0; k < gamma_; ++k) {
        draft_.forward_token(curr_tok, cur_pos + k, draft_kv, draft_block_table, draft_logits);
        auto q = logits_to_probs(draft_logits, params);
        int32_t next_tok = sample_from_probs(q);
        draft_tokens.push_back(next_tok);
        q_probs.push_back(std::move(q));
        curr_tok = next_tok;
    }

    // 2. Target verification phase: evaluate target model on [last_token_id, draft_0, ..., draft_{gamma-1}]
    //    (On GPU these gamma+1 positions run in a single parallel forward pass; on CPU we evaluate
    //     them sequentially into the target KV cache so attention state stays exact.)
    std::vector<std::vector<float>> p_probs;
    p_probs.reserve(gamma_ + 1);
    std::vector<float> target_logits(vocab);

    target_.forward_token(last_token_id, cur_pos, target_kv, target_block_table, target_logits);
    p_probs.push_back(logits_to_probs(target_logits, params));

    for (uint32_t k = 0; k < gamma_; ++k) {
        target_.forward_token(draft_tokens[k], cur_pos + 1 + k, target_kv, target_block_table, target_logits);
        p_probs.push_back(logits_to_probs(target_logits, params));
    }

    // 3. Modified rejection sampling (Leviathan et al., Algorithm 1)
    //    Guarantees output distribution is mathematically identical to sampling from p(x).
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::vector<int32_t> accepted;
    accepted.reserve(gamma_ + 1);
    uint32_t num_accepted = 0;
    bool rejected = false;

    for (uint32_t k = 0; k < gamma_; ++k) {
        const int32_t x = draft_tokens[k];
        const float px = p_probs[k][static_cast<size_t>(x)];
        const float qx = q_probs[k][static_cast<size_t>(x)];

        const float accept_prob = (qx > 0.0f) ? std::min(1.0f, px / qx) : (px > 0.0f ? 1.0f : 0.0f);
        if (u01(rng_) < accept_prob) {
            accepted.push_back(x);
            num_accepted += 1;
        } else {
            // Sample replacement token from normalized residual distribution max(0, p - q)
            std::vector<float> residual(vocab, 0.0f);
            double res_sum = 0.0;
            for (uint32_t i = 0; i < vocab; ++i) {
                float diff = std::max(0.0f, p_probs[k][i] - q_probs[k][i]);
                residual[i] = diff;
                res_sum += diff;
            }
            if (res_sum > 1e-12) {
                for (float& r : residual) r = static_cast<float>(r / res_sum);
                accepted.push_back(sample_from_probs(residual));
            } else {
                accepted.push_back(sample_from_probs(p_probs[k]));
            }
            rejected = true;
            break;
        }
    }

    // Bonus token if all gamma draft tokens were accepted:
    // Synchronize draft KV cache at position (cur_pos + gamma_) with draft_tokens[gamma_ - 1]
    // so draft_kv and target_kv remain aligned for the subsequent speculative step.
    if (!rejected) {
        if (gamma_ > 0) {
            draft_.forward_token(
                draft_tokens[gamma_ - 1], cur_pos + gamma_, draft_kv, draft_block_table, draft_logits);
        }
        accepted.push_back(sample_from_probs(p_probs[gamma_]));
    }

    stats_.total_steps += 1;
    stats_.total_draft_tokens += gamma_;
    stats_.total_accepted_tokens += num_accepted;
    stats_.total_emitted_tokens += accepted.size();

    return accepted;
}

} // namespace rescueserve
