#include "rescueserve/block_manager.hpp"

#include <algorithm>
#include <stdexcept>

namespace rescueserve {

BlockTableManager::BlockTableManager(
    uint32_t num_blocks, uint32_t block_size, bool enable_prefix_caching)
    : num_blocks_(num_blocks),
      block_size_(block_size),
      enable_prefix_caching_(enable_prefix_caching),
      blocks_(num_blocks) {
    free_list_.reserve(num_blocks);
    for (uint32_t i = 0; i < num_blocks; ++i) {
        blocks_[i].block_id = i;
        blocks_[i].ref_count = 0;
        free_list_.push_back(num_blocks - 1 - i); // Stack order: pop block 0 first
    }
}

uint32_t BlockTableManager::blocks_needed(uint32_t num_tokens) const noexcept {
    if (num_tokens == 0) return 0;
    return (num_tokens + block_size_ - 1) / block_size_;
}

bool BlockTableManager::can_allocate(uint32_t num_tokens) const noexcept {
    return blocks_needed(num_tokens) <= free_list_.size();
}

uint64_t BlockTableManager::hash_block(
    uint64_t parent_hash, const int32_t* tokens, uint32_t count) const noexcept {
    // 64-bit FNV-1a chained with parent_hash so identical token blocks at different prefixes stay distinct
    uint64_t h = 14695981039346656037ULL ^ parent_hash;
    for (uint32_t i = 0; i < count; ++i) {
        uint64_t v = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i]));
        h ^= v;
        h *= 1099511628211ULL;
    }
    return h == 0 ? 1ULL : h;
}

std::optional<uint32_t> BlockTableManager::pop_free_block() {
    if (free_list_.empty()) return std::nullopt;
    uint32_t id = free_list_.back();
    free_list_.pop_back();
    PhysicalBlock& blk = blocks_[id];
    if (blk.is_cached && blk.prefix_hash != 0) {
        prefix_hash_to_block_.erase(blk.prefix_hash);
        blk.is_cached = false;
        blk.prefix_hash = 0;
    }
    blk.ref_count = 1;
    return id;
}

void BlockTableManager::release_block(uint32_t block_id) {
    PhysicalBlock& blk = blocks_[block_id];
    if (blk.ref_count == 0) return;
    blk.ref_count -= 1;
    if (blk.ref_count == 0) {
        free_list_.push_back(block_id);
    }
}

bool BlockTableManager::allocate_sequence(uint64_t seq_id, const std::vector<int32_t>& prompt_tokens) {
    if (block_tables_.contains(seq_id)) {
        return false;
    }
    const uint32_t needed = blocks_needed(static_cast<uint32_t>(prompt_tokens.size()));
    std::vector<uint32_t> table;
    table.reserve(needed);

    uint64_t parent_hash = 0;
    uint32_t full_blocks = static_cast<uint32_t>(prompt_tokens.size()) / block_size_;

    for (uint32_t b = 0; b < needed; ++b) {
        bool reused = false;
        if (enable_prefix_caching_ && b < full_blocks) {
            uint64_t h = hash_block(parent_hash, prompt_tokens.data() + b * block_size_, block_size_);
            parent_hash = h;
            auto it = prefix_hash_to_block_.find(h);
            if (it != prefix_hash_to_block_.end()) {
                uint32_t phys_id = it->second;
                if (blocks_[phys_id].ref_count == 0) {
                    // Resurrect from free_list_
                    auto fl_it = std::find(free_list_.begin(), free_list_.end(), phys_id);
                    if (fl_it != free_list_.end()) {
                        free_list_.erase(fl_it);
                    }
                }
                blocks_[phys_id].ref_count += 1;
                table.push_back(phys_id);
                prefix_hits_ += 1;
                reused = true;
            } else {
                prefix_misses_ += 1;
            }
        }

        if (!reused) {
            auto phys = pop_free_block();
            if (!phys.has_value()) {
                // Rollback partially allocated blocks
                for (uint32_t id : table) {
                    release_block(id);
                }
                return false;
            }
            table.push_back(*phys);
        }
    }

    block_tables_.emplace(seq_id, std::move(table));
    return true;
}

bool BlockTableManager::append_slots(uint64_t seq_id, uint32_t new_total_tokens) {
    auto it = block_tables_.find(seq_id);
    if (it == block_tables_.end()) return false;
    const uint32_t needed = blocks_needed(new_total_tokens);
    while (it->second.size() < needed) {
        auto phys = pop_free_block();
        if (!phys.has_value()) {
            return false;
        }
        it->second.push_back(*phys);
    }
    return true;
}

bool BlockTableManager::fork_sequence(uint64_t src_seq_id, uint64_t dst_seq_id) {
    auto it = block_tables_.find(src_seq_id);
    if (it == block_tables_.end() || block_tables_.contains(dst_seq_id)) {
        return false;
    }
    std::vector<uint32_t> copied = it->second;
    for (uint32_t phys_id : copied) {
        blocks_[phys_id].ref_count += 1;
    }
    block_tables_.emplace(dst_seq_id, std::move(copied));
    return true;
}

void BlockTableManager::free_sequence(uint64_t seq_id) {
    auto it = block_tables_.find(seq_id);
    if (it == block_tables_.end()) return;
    for (uint32_t phys_id : it->second) {
        release_block(phys_id);
    }
    block_tables_.erase(it);
}

const std::vector<uint32_t>& BlockTableManager::get_block_table(uint64_t seq_id) const {
    auto it = block_tables_.find(seq_id);
    if (it == block_tables_.end()) {
        throw std::out_of_range("Unknown seq_id in BlockTableManager");
    }
    return it->second;
}

bool BlockTableManager::has_sequence(uint64_t seq_id) const noexcept {
    return block_tables_.contains(seq_id);
}

std::optional<std::pair<uint32_t, uint32_t>> BlockTableManager::ensure_writable_tail(uint64_t seq_id) {
    auto it = block_tables_.find(seq_id);
    if (it == block_tables_.end() || it->second.empty()) return std::nullopt;
    uint32_t& tail_id = it->second.back();
    if (blocks_[tail_id].ref_count <= 1) {
        return std::nullopt;
    }
    auto new_blk = pop_free_block();
    if (!new_blk.has_value()) {
        throw std::runtime_error("Out of physical KV blocks during Copy-on-Write");
    }
    uint32_t old_id = tail_id;
    release_block(old_id);
    tail_id = *new_blk;
    cow_copies_ += 1;
    return std::make_pair(old_id, *new_blk);
}

void BlockTableManager::cache_full_blocks(uint64_t seq_id, const std::vector<int32_t>& tokens) {
    if (!enable_prefix_caching_) return;
    auto it = block_tables_.find(seq_id);
    if (it == block_tables_.end()) return;

    const uint32_t full_blocks = static_cast<uint32_t>(tokens.size()) / block_size_;
    const uint32_t limit = std::min<uint32_t>(full_blocks, static_cast<uint32_t>(it->second.size()));
    uint64_t parent_hash = 0;

    for (uint32_t b = 0; b < limit; ++b) {
        uint64_t h = hash_block(parent_hash, tokens.data() + b * block_size_, block_size_);
        parent_hash = h;
        uint32_t phys_id = it->second[b];
        if (!blocks_[phys_id].is_cached) {
            blocks_[phys_id].is_cached = true;
            blocks_[phys_id].prefix_hash = h;
            prefix_hash_to_block_[h] = phys_id;
        }
    }
}

BlockManagerStats BlockTableManager::stats() const noexcept {
    BlockManagerStats s{};
    s.total_blocks = num_blocks_;
    s.free_blocks = static_cast<uint32_t>(free_list_.size());
    s.used_blocks = num_blocks_ - s.free_blocks;
    s.cached_prefix_blocks = static_cast<uint32_t>(prefix_hash_to_block_.size());
    s.prefix_cache_hits = prefix_hits_;
    s.prefix_cache_misses = prefix_misses_;
    s.cow_copies = cow_copies_;
    return s;
}

} // namespace rescueserve
