#include "rescueserve/kv_cache.hpp"
#include "rescueserve/quant.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace rescueserve {

KVCachePool::KVCachePool(const ModelConfig& model_cfg, const EngineConfig& engine_cfg)
    : num_layers_(model_cfg.num_hidden_layers),
      num_blocks_(engine_cfg.num_gpu_blocks),
      block_size_(engine_cfg.block_size),
      num_kv_heads_(model_cfg.num_key_value_heads),
      head_dim_(model_cfg.head_dim()),
      group_size_(std::min(engine_cfg.kv_quant_group_size, model_cfg.head_dim())),
      groups_per_head_((head_dim_ + group_size_ - 1) / group_size_),
      packed_bytes_per_head_((head_dim_ + 1) / 2),
      dtype_(engine_cfg.kv_dtype) {
    const size_t total_slots = static_cast<size_t>(num_layers_) * num_blocks_ * block_size_ * num_kv_heads_;

    switch (dtype_) {
        case KVCacheDType::FP16:
            k_fp16_.assign(total_slots * head_dim_, 0);
            v_fp16_.assign(total_slots * head_dim_, 0);
            break;
        case KVCacheDType::FP8_E4M3:
            k_fp8_.assign(total_slots * head_dim_, 0);
            v_fp8_.assign(total_slots * head_dim_, 0);
            k_scales_.assign(total_slots * groups_per_head_, 1.0f);
            v_scales_.assign(total_slots * groups_per_head_, 1.0f);
            break;
        case KVCacheDType::INT4:
            k_int4_.assign(total_slots * packed_bytes_per_head_, 0);
            v_int4_.assign(total_slots * packed_bytes_per_head_, 0);
            k_scales_.assign(total_slots * groups_per_head_, 1.0f);
            v_scales_.assign(total_slots * groups_per_head_, 1.0f);
            k_zeros_.assign(total_slots * groups_per_head_, 0.0f);
            v_zeros_.assign(total_slots * groups_per_head_, 0.0f);
            break;
    }
}

void KVCachePool::write_token_kv(
    uint32_t layer_idx,
    uint32_t physical_block_id,
    uint32_t block_offset,
    std::span<const float> k_vec,
    std::span<const float> v_vec) {
    for (uint32_t h = 0; h < num_kv_heads_; ++h) {
        const size_t slot = slot_index(layer_idx, physical_block_id, block_offset, h);
        const auto k_head = k_vec.subspan(static_cast<size_t>(h) * head_dim_, head_dim_);
        const auto v_head = v_vec.subspan(static_cast<size_t>(h) * head_dim_, head_dim_);

        switch (dtype_) {
            case KVCacheDType::FP16: {
                const size_t base = slot * head_dim_;
                for (uint32_t d = 0; d < head_dim_; ++d) {
                    k_fp16_[base + d] = float_to_fp16(k_head[d]);
                    v_fp16_[base + d] = float_to_fp16(v_head[d]);
                }
                break;
            }
            case KVCacheDType::FP8_E4M3: {
                const size_t base = slot * head_dim_;
                const size_t sbase = slot * groups_per_head_;
                quantize_fp8_e4m3(
                    k_head,
                    std::span<uint8_t>(k_fp8_.data() + base, head_dim_),
                    std::span<float>(k_scales_.data() + sbase, groups_per_head_),
                    group_size_);
                quantize_fp8_e4m3(
                    v_head,
                    std::span<uint8_t>(v_fp8_.data() + base, head_dim_),
                    std::span<float>(v_scales_.data() + sbase, groups_per_head_),
                    group_size_);
                break;
            }
            case KVCacheDType::INT4: {
                const size_t base = slot * packed_bytes_per_head_;
                const size_t sbase = slot * groups_per_head_;
                quantize_int4_asym(
                    k_head,
                    std::span<uint8_t>(k_int4_.data() + base, packed_bytes_per_head_),
                    std::span<float>(k_scales_.data() + sbase, groups_per_head_),
                    std::span<float>(k_zeros_.data() + sbase, groups_per_head_),
                    group_size_);
                quantize_int4_asym(
                    v_head,
                    std::span<uint8_t>(v_int4_.data() + base, packed_bytes_per_head_),
                    std::span<float>(v_scales_.data() + sbase, groups_per_head_),
                    std::span<float>(v_zeros_.data() + sbase, groups_per_head_),
                    group_size_);
                break;
            }
        }
    }
}

void KVCachePool::copy_block(uint32_t src_block_id, uint32_t dst_block_id) {
    if (src_block_id == dst_block_id) return;
    const size_t slots_per_block = static_cast<size_t>(block_size_) * num_kv_heads_;

    for (uint32_t l = 0; l < num_layers_; ++l) {
        const size_t src_slot = slot_index(l, src_block_id, 0, 0);
        const size_t dst_slot = slot_index(l, dst_block_id, 0, 0);

        switch (dtype_) {
            case KVCacheDType::FP16: {
                const size_t elems = slots_per_block * head_dim_;
                std::memcpy(k_fp16_.data() + dst_slot * head_dim_,
                            k_fp16_.data() + src_slot * head_dim_, elems * sizeof(uint16_t));
                std::memcpy(v_fp16_.data() + dst_slot * head_dim_,
                            v_fp16_.data() + src_slot * head_dim_, elems * sizeof(uint16_t));
                break;
            }
            case KVCacheDType::FP8_E4M3: {
                const size_t elems = slots_per_block * head_dim_;
                const size_t selems = slots_per_block * groups_per_head_;
                std::memcpy(k_fp8_.data() + dst_slot * head_dim_,
                            k_fp8_.data() + src_slot * head_dim_, elems);
                std::memcpy(v_fp8_.data() + dst_slot * head_dim_,
                            v_fp8_.data() + src_slot * head_dim_, elems);
                std::memcpy(k_scales_.data() + dst_slot * groups_per_head_,
                            k_scales_.data() + src_slot * groups_per_head_, selems * sizeof(float));
                std::memcpy(v_scales_.data() + dst_slot * groups_per_head_,
                            v_scales_.data() + src_slot * groups_per_head_, selems * sizeof(float));
                break;
            }
            case KVCacheDType::INT4: {
                const size_t bytes = slots_per_block * packed_bytes_per_head_;
                const size_t selems = slots_per_block * groups_per_head_;
                std::memcpy(k_int4_.data() + dst_slot * packed_bytes_per_head_,
                            k_int4_.data() + src_slot * packed_bytes_per_head_, bytes);
                std::memcpy(v_int4_.data() + dst_slot * packed_bytes_per_head_,
                            v_int4_.data() + src_slot * packed_bytes_per_head_, bytes);
                std::memcpy(k_scales_.data() + dst_slot * groups_per_head_,
                            k_scales_.data() + src_slot * groups_per_head_, selems * sizeof(float));
                std::memcpy(v_scales_.data() + dst_slot * groups_per_head_,
                            v_scales_.data() + src_slot * groups_per_head_, selems * sizeof(float));
                std::memcpy(k_zeros_.data() + dst_slot * groups_per_head_,
                            k_zeros_.data() + src_slot * groups_per_head_, selems * sizeof(float));
                std::memcpy(v_zeros_.data() + dst_slot * groups_per_head_,
                            v_zeros_.data() + src_slot * groups_per_head_, selems * sizeof(float));
                break;
            }
        }
    }
}

float KVCachePool::dot_query_key(
    uint32_t layer_idx,
    uint32_t physical_block_id,
    uint32_t block_offset,
    uint32_t kv_head_idx,
    std::span<const float> query_head) const noexcept {
    const size_t slot = slot_index(layer_idx, physical_block_id, block_offset, kv_head_idx);
    switch (dtype_) {
        case KVCacheDType::FP16:
            return dot_f32_fp16(
                query_head,
                std::span<const uint16_t>(k_fp16_.data() + slot * head_dim_, head_dim_));
        case KVCacheDType::FP8_E4M3:
            return dot_f32_fp8_e4m3(
                query_head,
                std::span<const uint8_t>(k_fp8_.data() + slot * head_dim_, head_dim_),
                std::span<const float>(k_scales_.data() + slot * groups_per_head_, groups_per_head_),
                group_size_);
        case KVCacheDType::INT4:
            return dot_f32_int4_asym(
                query_head,
                std::span<const uint8_t>(k_int4_.data() + slot * packed_bytes_per_head_, packed_bytes_per_head_),
                std::span<const float>(k_scales_.data() + slot * groups_per_head_, groups_per_head_),
                std::span<const float>(k_zeros_.data() + slot * groups_per_head_, groups_per_head_),
                group_size_);
    }
    return 0.0f;
}

void KVCachePool::accumulate_weighted_value(
    uint32_t layer_idx,
    uint32_t physical_block_id,
    uint32_t block_offset,
    uint32_t kv_head_idx,
    float weight,
    std::span<float> out_head) const noexcept {
    const size_t slot = slot_index(layer_idx, physical_block_id, block_offset, kv_head_idx);
    switch (dtype_) {
        case KVCacheDType::FP16:
            axpy_fp16(
                weight,
                std::span<const uint16_t>(v_fp16_.data() + slot * head_dim_, head_dim_),
                out_head);
            break;
        case KVCacheDType::FP8_E4M3:
            axpy_fp8_e4m3(
                weight,
                std::span<const uint8_t>(v_fp8_.data() + slot * head_dim_, head_dim_),
                std::span<const float>(v_scales_.data() + slot * groups_per_head_, groups_per_head_),
                group_size_,
                out_head);
            break;
        case KVCacheDType::INT4:
            axpy_int4_asym(
                weight,
                std::span<const uint8_t>(v_int4_.data() + slot * packed_bytes_per_head_, packed_bytes_per_head_),
                std::span<const float>(v_scales_.data() + slot * groups_per_head_, groups_per_head_),
                std::span<const float>(v_zeros_.data() + slot * groups_per_head_, groups_per_head_),
                group_size_,
                out_head);
            break;
    }
}

void KVCachePool::read_key_f32(
    uint32_t layer_idx,
    uint32_t physical_block_id,
    uint32_t block_offset,
    uint32_t kv_head_idx,
    std::span<float> dst) const noexcept {
    const size_t slot = slot_index(layer_idx, physical_block_id, block_offset, kv_head_idx);
    switch (dtype_) {
        case KVCacheDType::FP16:
            for (uint32_t d = 0; d < head_dim_; ++d) {
                dst[d] = fp16_to_float(k_fp16_[slot * head_dim_ + d]);
            }
            break;
        case KVCacheDType::FP8_E4M3:
            dequantize_fp8_e4m3(
                std::span<const uint8_t>(k_fp8_.data() + slot * head_dim_, head_dim_),
                std::span<const float>(k_scales_.data() + slot * groups_per_head_, groups_per_head_),
                dst, group_size_);
            break;
        case KVCacheDType::INT4:
            dequantize_int4_asym(
                std::span<const uint8_t>(k_int4_.data() + slot * packed_bytes_per_head_, packed_bytes_per_head_),
                std::span<const float>(k_scales_.data() + slot * groups_per_head_, groups_per_head_),
                std::span<const float>(k_zeros_.data() + slot * groups_per_head_, groups_per_head_),
                dst, group_size_);
            break;
    }
}

void KVCachePool::read_value_f32(
    uint32_t layer_idx,
    uint32_t physical_block_id,
    uint32_t block_offset,
    uint32_t kv_head_idx,
    std::span<float> dst) const noexcept {
    const size_t slot = slot_index(layer_idx, physical_block_id, block_offset, kv_head_idx);
    switch (dtype_) {
        case KVCacheDType::FP16:
            for (uint32_t d = 0; d < head_dim_; ++d) {
                dst[d] = fp16_to_float(v_fp16_[slot * head_dim_ + d]);
            }
            break;
        case KVCacheDType::FP8_E4M3:
            dequantize_fp8_e4m3(
                std::span<const uint8_t>(v_fp8_.data() + slot * head_dim_, head_dim_),
                std::span<const float>(v_scales_.data() + slot * groups_per_head_, groups_per_head_),
                dst, group_size_);
            break;
        case KVCacheDType::INT4:
            dequantize_int4_asym(
                std::span<const uint8_t>(v_int4_.data() + slot * packed_bytes_per_head_, packed_bytes_per_head_),
                std::span<const float>(v_scales_.data() + slot * groups_per_head_, groups_per_head_),
                std::span<const float>(v_zeros_.data() + slot * groups_per_head_, groups_per_head_),
                dst, group_size_);
            break;
    }
}

size_t KVCachePool::allocated_bytes() const noexcept {
    return k_fp16_.size() * sizeof(uint16_t)
         + v_fp16_.size() * sizeof(uint16_t)
         + k_fp8_.size() * sizeof(uint8_t)
         + v_fp8_.size() * sizeof(uint8_t)
         + k_int4_.size() * sizeof(uint8_t)
         + v_int4_.size() * sizeof(uint8_t)
         + k_scales_.size() * sizeof(float)
         + v_scales_.size() * sizeof(float)
         + k_zeros_.size() * sizeof(float)
         + v_zeros_.size() * sizeof(float);
}

size_t KVCachePool::fp16_equivalent_bytes() const noexcept {
    const size_t total_slots = static_cast<size_t>(num_layers_) * num_blocks_ * block_size_ * num_kv_heads_;
    return 2ULL * total_slots * head_dim_ * sizeof(uint16_t);
}

double KVCachePool::compression_ratio() const noexcept {
    const size_t alloc = allocated_bytes();
    if (alloc == 0) return 1.0;
    return static_cast<double>(fp16_equivalent_bytes()) / static_cast<double>(alloc);
}

} // namespace rescueserve
