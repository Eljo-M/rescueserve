#pragma once

#include "rescueserve/config.hpp"
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace rescueserve {

// Physical KV-cache storage pool organized into fixed-size pages (blocks).
// Layout per (layer, block_id, token_offset, kv_head): contiguous `head_dim` vector.
// Supports FP16, FP8_E4M3 (per-group scale), and asymmetric INT4 (packed nibbles + per-group scale/zero).
class KVCachePool {
public:
    KVCachePool(const ModelConfig& model_cfg, const EngineConfig& engine_cfg);

    // Writes one token's K and V vectors across all kv_heads for a specific layer & physical slot
    void write_token_kv(
        uint32_t layer_idx,
        uint32_t physical_block_id,
        uint32_t block_offset,
        std::span<const float> k_vec, // [num_kv_heads * head_dim]
        std::span<const float> v_vec  // [num_kv_heads * head_dim]
    );

    // Copies an entire physical block across all layers (used for Copy-on-Write)
    void copy_block(uint32_t src_block_id, uint32_t dst_block_id);

    // Compute query dot key for a single (layer, block, offset, kv_head) without extra allocations
    float dot_query_key(
        uint32_t layer_idx,
        uint32_t physical_block_id,
        uint32_t block_offset,
        uint32_t kv_head_idx,
        std::span<const float> query_head) const noexcept;

    // Accumulate weight * value into out_head for a single (layer, block, offset, kv_head)
    void accumulate_weighted_value(
        uint32_t layer_idx,
        uint32_t physical_block_id,
        uint32_t block_offset,
        uint32_t kv_head_idx,
        float weight,
        std::span<float> out_head) const noexcept;

    // Dequantizes a stored K or V head vector to FP32 (for validation & accuracy retention metrics)
    void read_key_f32(
        uint32_t layer_idx,
        uint32_t physical_block_id,
        uint32_t block_offset,
        uint32_t kv_head_idx,
        std::span<float> dst) const noexcept;

    void read_value_f32(
        uint32_t layer_idx,
        uint32_t physical_block_id,
        uint32_t block_offset,
        uint32_t kv_head_idx,
        std::span<float> dst) const noexcept;

    // Exact byte footprint of the allocated KV pool vs equivalent FP16 baseline
    size_t allocated_bytes() const noexcept;
    size_t fp16_equivalent_bytes() const noexcept;
    double compression_ratio() const noexcept;

    KVCacheDType dtype() const noexcept { return dtype_; }
    uint32_t block_size() const noexcept { return block_size_; }
    uint32_t num_blocks() const noexcept { return num_blocks_; }
    uint32_t quant_group_size() const noexcept { return group_size_; }

private:
    size_t slot_index(uint32_t layer, uint32_t block_id, uint32_t offset, uint32_t kv_head) const noexcept {
        return (((static_cast<size_t>(layer) * num_blocks_ + block_id) * block_size_ + offset)
                * num_kv_heads_ + kv_head);
    }

    uint32_t num_layers_;
    uint32_t num_blocks_;
    uint32_t block_size_;
    uint32_t num_kv_heads_;
    uint32_t head_dim_;
    uint32_t group_size_;
    uint32_t groups_per_head_;
    uint32_t packed_bytes_per_head_;
    KVCacheDType dtype_;

    // Only the active dtype's buffers are populated
    std::vector<uint16_t> k_fp16_;
    std::vector<uint16_t> v_fp16_;

    std::vector<uint8_t> k_fp8_;
    std::vector<uint8_t> v_fp8_;
    std::vector<float> k_scales_;
    std::vector<float> v_scales_;

    std::vector<uint8_t> k_int4_;
    std::vector<uint8_t> v_int4_;
    std::vector<float> k_zeros_;
    std::vector<float> v_zeros_;
};

} // namespace rescueserve
