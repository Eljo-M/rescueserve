#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace rescueserve::cuda {

enum class KVDType : int32_t {
    FP16 = 0,
    FP8_E4M3 = 1,
    INT4_ASYM = 2
};

// Launches warp-parallel PagedAttention v1 with block-table indirection and
// on-the-fly INT4 / FP8_E4M3 / FP16 KV-cache dequantization.
void launch_paged_attention_v1(
    half* out,                        // [num_seqs, num_q_heads, head_dim]
    const half* q,                    // [num_seqs, num_q_heads, head_dim]
    const uint8_t* k_cache,           // physical KV pages (layout depends on kv_dtype)
    const uint8_t* v_cache,
    const float* k_scales,            // [num_blocks, block_size, num_kv_heads, groups_per_head]
    const float* k_zeros,             // nullptr for FP16/FP8; populated for INT4_ASYM
    const float* v_scales,
    const float* v_zeros,
    const int32_t* block_tables,      // [num_seqs, max_num_blocks_per_seq]
    const int32_t* context_lens,      // [num_seqs]
    int32_t num_seqs,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t max_num_blocks_per_seq,
    int32_t group_size,
    float scale,
    KVDType kv_dtype,
    cudaStream_t stream = nullptr);

void launch_reshape_and_cache_int4(
    const half* k_in,                 // [num_tokens, num_kv_heads, head_dim]
    const half* v_in,
    uint8_t* k_cache_packed,          // [num_blocks, block_size, num_kv_heads, head_dim / 2]
    uint8_t* v_cache_packed,
    float* k_scales,                  // [num_blocks, block_size, num_kv_heads, groups_per_head]
    float* k_zeros,
    float* v_scales,
    float* v_zeros,
    const int64_t* slot_mapping,      // [num_tokens] -> physical_block * block_size + offset
    int32_t num_tokens,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t group_size,
    cudaStream_t stream = nullptr);

void launch_fused_rmsnorm(
    const half* x,
    const half* weight,
    half* out,
    int32_t num_tokens,
    int32_t hidden_size,
    float eps,
    cudaStream_t stream = nullptr);

void launch_fused_swiglu(
    const half* gate,
    const half* up,
    half* out,
    int32_t num_elements,
    cudaStream_t stream = nullptr);

} // namespace rescueserve::cuda
