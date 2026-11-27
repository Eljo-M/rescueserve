#pragma once

#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

namespace rescueserve {

struct PhysicalBlock {
    uint32_t block_id = 0;
    uint32_t ref_count = 0;
    uint64_t prefix_hash = 0; // Non-zero when cached for prefix sharing
    bool is_cached = false;
};

struct BlockManagerStats {
    uint32_t total_blocks = 0;
    uint32_t used_blocks = 0;
    uint32_t free_blocks = 0;
    uint32_t cached_prefix_blocks = 0;
    uint64_t prefix_cache_hits = 0;
    uint64_t prefix_cache_misses = 0;
    uint64_t cow_copies = 0;
};

// Manages physical KV-cache pages and per-sequence logical->physical block tables.
// Supports copy-on-write (CoW) for shared prefixes and speculative branching, plus
// hash-indexed prefix caching (useful for shared disaster triage system prompts).
class BlockTableManager {
public:
    BlockTableManager(uint32_t num_blocks, uint32_t block_size, bool enable_prefix_caching = true);

    bool can_allocate(uint32_t num_tokens) const noexcept;
    uint32_t blocks_needed(uint32_t num_tokens) const noexcept;

    // Allocates initial blocks for a sequence (optionally reusing prefix-cached blocks)
    bool allocate_sequence(uint64_t seq_id, const std::vector<int32_t>& prompt_tokens);

    // Ensures the sequence has physical capacity for `new_total_tokens`
    bool append_slots(uint64_t seq_id, uint32_t new_total_tokens);

    // Fork a sequence's block table via Copy-on-Write (increments ref_counts without copying data)
    bool fork_sequence(uint64_t src_seq_id, uint64_t dst_seq_id);

    // Releases all blocks owned by a sequence (returning unreferenced blocks to the free pool)
    void free_sequence(uint64_t seq_id);

    // Returns the logical->physical block table for a sequence
    const std::vector<uint32_t>& get_block_table(uint64_t seq_id) const;
    bool has_sequence(uint64_t seq_id) const noexcept;

    // If the last block is shared (ref_count > 1), allocates a private physical block
    // and returns {old_block_id, new_block_id} so KVCachePool can copy its contents.
    std::optional<std::pair<uint32_t, uint32_t>> ensure_writable_tail(uint64_t seq_id);

    // Registers full prompt blocks in prefix cache for future sequences
    void cache_full_blocks(uint64_t seq_id, const std::vector<int32_t>& tokens);

    uint32_t block_size() const noexcept { return block_size_; }
    uint32_t num_free_blocks() const noexcept { return static_cast<uint32_t>(free_list_.size()); }
    BlockManagerStats stats() const noexcept;

private:
    uint64_t hash_block(uint64_t parent_hash, const int32_t* tokens, uint32_t count) const noexcept;
    std::optional<uint32_t> pop_free_block();
    void release_block(uint32_t block_id);

    uint32_t num_blocks_;
    uint32_t block_size_;
    bool enable_prefix_caching_;

    std::vector<PhysicalBlock> blocks_;
    std::vector<uint32_t> free_list_;
    std::unordered_map<uint64_t, std::vector<uint32_t>> block_tables_;
    std::unordered_map<uint64_t, uint32_t> prefix_hash_to_block_;

    uint64_t prefix_hits_ = 0;
    uint64_t prefix_misses_ = 0;
    uint64_t cow_copies_ = 0;
};

} // namespace rescueserve
