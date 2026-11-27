#include "rescueserve/scheduler.hpp"

#include <algorithm>
#include <stdexcept>

namespace rescueserve {

ContinuousBatchScheduler::ContinuousBatchScheduler(const EngineConfig& cfg, BlockTableManager& block_mgr)
    : cfg_(cfg), block_mgr_(block_mgr) {}

uint64_t ContinuousBatchScheduler::add_request(
    std::vector<int32_t> prompt_tokens,
    SamplingParams sampling,
    RequestPriority priority) {
    if (prompt_tokens.empty()) {
        throw std::invalid_argument("Prompt tokens must not be empty");
    }
    const uint64_t id = next_seq_id_++;
    Sequence seq{};
    seq.seq_id = id;
    seq.priority = priority;
    seq.sampling = sampling;
    seq.status = SequenceStatus::WAITING;
    seq.prompt_tokens = std::move(prompt_tokens);
    seq.arrival_time = std::chrono::steady_clock::now();

    sequences_.emplace(id, std::move(seq));
    waiting_.push_back(id);
    sort_waiting_by_priority();
    return id;
}

void ContinuousBatchScheduler::sort_waiting_by_priority() {
    std::stable_sort(waiting_.begin(), waiting_.end(), [this](uint64_t a, uint64_t b) {
        const auto& sa = sequences_.at(a);
        const auto& sb = sequences_.at(b);
        return static_cast<uint8_t>(sa.priority) > static_cast<uint8_t>(sb.priority);
    });
}

ScheduledTokenBatch ContinuousBatchScheduler::schedule_step() {
    ScheduledTokenBatch batch{};
    uint32_t token_budget = cfg_.max_batch_tokens;

    // 1. Schedule already-running sequences first (decode or continuing chunked prefill).
    //    If KV cache runs out of physical blocks, preempt lowest-priority running sequence.
    std::vector<uint64_t> next_running;
    next_running.reserve(running_.size());

    // Sort running by priority descending so lowest-priority sequences sit at the back if preemption is needed
    std::stable_sort(running_.begin(), running_.end(), [this](uint64_t a, uint64_t b) {
        return static_cast<uint8_t>(sequences_.at(a).priority) >
               static_cast<uint8_t>(sequences_.at(b).priority);
    });

    for (size_t i = 0; i < running_.size(); ++i) {
        uint64_t seq_id = running_[i];
        auto& seq = sequences_.at(seq_id);
        if (seq.status == SequenceStatus::FINISHED) {
            continue;
        }
        if (token_budget == 0) {
            next_running.push_back(seq_id);
            continue;
        }

        uint32_t tokens_to_run = 1;
        if (seq.is_prefill()) {
            const uint32_t remaining_prompt =
                static_cast<uint32_t>(seq.prompt_tokens.size()) - seq.num_computed_tokens;
            tokens_to_run = std::min(remaining_prompt, token_budget);
        }

        const uint32_t target_len = seq.num_computed_tokens + tokens_to_run;
        // Ensure physical KV slots exist; preempt lowest-priority running tail if needed
        while (!block_mgr_.append_slots(seq_id, target_len)) {
            if (running_.size() > i + 1) {
                uint64_t victim_id = running_.back();
                running_.pop_back();
                auto& victim = sequences_.at(victim_id);
                block_mgr_.free_sequence(victim_id);
                victim.status = SequenceStatus::PREEMPTED;
                victim.num_computed_tokens = 0;
                waiting_.push_back(victim_id);
                batch.preempted_seq_ids.push_back(victim_id);
            } else {
                break;
            }
        }

        if (block_mgr_.has_sequence(seq_id) &&
            block_mgr_.get_block_table(seq_id).size() >= block_mgr_.blocks_needed(target_len)) {
            batch.seq_ids.push_back(seq_id);
            batch.num_tokens_per_seq.push_back(tokens_to_run);
            batch.total_tokens += tokens_to_run;
            token_budget -= tokens_to_run;
            next_running.push_back(seq_id);
        } else {
            // Even after preemption, not enough blocks; re-queue
            block_mgr_.free_sequence(seq_id);
            seq.status = SequenceStatus::PREEMPTED;
            seq.num_computed_tokens = 0;
            waiting_.push_back(seq_id);
            batch.preempted_seq_ids.push_back(seq_id);
        }
    }
    running_ = std::move(next_running);

    // 2. Admit waiting sequences (highest priority first) while batch size & token budget allow
    sort_waiting_by_priority();
    std::vector<uint64_t> still_waiting;
    still_waiting.reserve(waiting_.size());

    for (uint64_t seq_id : waiting_) {
        auto& seq = sequences_.at(seq_id);
        if (running_.size() >= cfg_.max_batch_size || token_budget == 0) {
            still_waiting.push_back(seq_id);
            continue;
        }
        if (!block_mgr_.can_allocate(seq.total_len())) {
            still_waiting.push_back(seq_id);
            continue;
        }
        if (!block_mgr_.allocate_sequence(seq_id, seq.prompt_tokens)) {
            still_waiting.push_back(seq_id);
            continue;
        }
        // If this sequence was preempted after generating tokens, also ensure slots for output_tokens
        if (!seq.output_tokens.empty()) {
            block_mgr_.append_slots(seq_id, seq.total_len());
        }

        seq.status = SequenceStatus::RUNNING;
        const uint32_t remaining = seq.total_len() - seq.num_computed_tokens;
        const uint32_t chunk = std::min(remaining, token_budget);
        running_.push_back(seq_id);
        batch.seq_ids.push_back(seq_id);
        batch.num_tokens_per_seq.push_back(chunk);
        batch.total_tokens += chunk;
        token_budget -= chunk;
    }

    waiting_ = std::move(still_waiting);
    return batch;
}

void ContinuousBatchScheduler::record_generated_token(uint64_t seq_id, int32_t token_id) {
    auto& seq = sequences_.at(seq_id);
    if (!seq.has_first_token) {
        seq.first_token_time = std::chrono::steady_clock::now();
        seq.has_first_token = true;
    }
    seq.output_tokens.push_back(token_id);

    const bool hit_eos = (seq.sampling.eos_token_id >= 0 && token_id == seq.sampling.eos_token_id);
    const bool hit_limit = (seq.output_tokens.size() >= seq.sampling.max_new_tokens);
    if (hit_eos || hit_limit) {
        finish_sequence(seq_id);
    }
}

void ContinuousBatchScheduler::finish_sequence(uint64_t seq_id) {
    auto& seq = sequences_.at(seq_id);
    if (seq.status == SequenceStatus::FINISHED) return;
    seq.status = SequenceStatus::FINISHED;
    seq.finish_time = std::chrono::steady_clock::now();

    block_mgr_.cache_full_blocks(seq_id, seq.prompt_tokens);
    block_mgr_.free_sequence(seq_id);
    running_.erase(std::remove(running_.begin(), running_.end(), seq_id), running_.end());
    finished_.push_back(seq_id);
}

Sequence& ContinuousBatchScheduler::get_sequence(uint64_t seq_id) {
    return sequences_.at(seq_id);
}

const Sequence& ContinuousBatchScheduler::get_sequence(uint64_t seq_id) const {
    return sequences_.at(seq_id);
}

bool ContinuousBatchScheduler::has_unfinished() const noexcept {
    return !waiting_.empty() || !running_.empty();
}

} // namespace rescueserve
