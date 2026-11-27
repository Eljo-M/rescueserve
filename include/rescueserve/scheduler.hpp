#pragma once

#include "rescueserve/block_manager.hpp"
#include "rescueserve/config.hpp"
#include <chrono>
#include <cstdint>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

namespace rescueserve {

enum class SequenceStatus : uint8_t {
    WAITING = 0,
    RUNNING = 1,
    PREEMPTED = 2,
    FINISHED = 3
};

struct Sequence {
    uint64_t seq_id = 0;
    RequestPriority priority = RequestPriority::ROUTINE;
    SamplingParams sampling{};
    SequenceStatus status = SequenceStatus::WAITING;

    std::vector<int32_t> prompt_tokens;
    std::vector<int32_t> output_tokens;
    uint32_t num_computed_tokens = 0; // Supports chunked prefill + incremental decode

    std::chrono::steady_clock::time_point arrival_time{};
    std::chrono::steady_clock::time_point first_token_time{};
    std::chrono::steady_clock::time_point finish_time{};
    bool has_first_token = false;

    uint32_t total_len() const noexcept {
        return static_cast<uint32_t>(prompt_tokens.size() + output_tokens.size());
    }
    bool is_prefill() const noexcept {
        return num_computed_tokens < prompt_tokens.size();
    }
    double ttft_ms() const noexcept {
        if (!has_first_token) return 0.0;
        return std::chrono::duration<double, std::milli>(first_token_time - arrival_time).count();
    }
    double total_latency_ms() const noexcept {
        if (status != SequenceStatus::FINISHED) return 0.0;
        return std::chrono::duration<double, std::milli>(finish_time - arrival_time).count();
    }
};

struct ScheduledTokenBatch {
    // Sequences scheduled for this iteration
    std::vector<uint64_t> seq_ids;
    // Number of tokens to process per scheduled sequence (supports chunked prefill & decode=1)
    std::vector<uint32_t> num_tokens_per_seq;
    // Sequences preempted during this step due to KV-cache pressure
    std::vector<uint64_t> preempted_seq_ids;
    uint32_t total_tokens = 0;
};

// Continuous iteration-level batching scheduler with disaster-triage priority ordering
// (CRITICAL > URGENT > ROUTINE, FIFO within priority) and KV-block preemption under memory pressure.
class ContinuousBatchScheduler {
public:
    ContinuousBatchScheduler(const EngineConfig& cfg, BlockTableManager& block_mgr);

    uint64_t add_request(
        std::vector<int32_t> prompt_tokens,
        SamplingParams sampling = {},
        RequestPriority priority = RequestPriority::ROUTINE);

    // Schedules one iteration step combining active decode sequences + waiting prefill chunks
    ScheduledTokenBatch schedule_step();

    // Records newly generated token for a sequence and marks FINISHED if EOS or max_new_tokens reached
    void record_generated_token(uint64_t seq_id, int32_t token_id);

    // Releases finished sequence KV blocks
    void finish_sequence(uint64_t seq_id);

    Sequence& get_sequence(uint64_t seq_id);
    const Sequence& get_sequence(uint64_t seq_id) const;

    bool has_unfinished() const noexcept;
    size_t num_waiting() const noexcept { return waiting_.size(); }
    size_t num_running() const noexcept { return running_.size(); }
    size_t num_finished() const noexcept { return finished_.size(); }

private:
    void sort_waiting_by_priority();

    EngineConfig cfg_;
    BlockTableManager& block_mgr_;
    uint64_t next_seq_id_ = 1;

    std::unordered_map<uint64_t, Sequence> sequences_;
    std::vector<uint64_t> waiting_;
    std::vector<uint64_t> running_;
    std::vector<uint64_t> finished_;
};

} // namespace rescueserve
