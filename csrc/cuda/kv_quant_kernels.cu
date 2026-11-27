#include "paged_attention.cuh"

#include <cfloat>
#include <cmath>

namespace rescueserve::cuda {

namespace {

// Fused reshape_and_cache_int4 kernel:
// One thread block handles one (token_idx, kv_head_idx), quantizing each group of `group_size`
// elements into packed 4-bit nibbles + (scale, zero) directly into the paged KV cache.
__global__ void reshape_and_cache_int4_kernel(
    const half* __restrict__ k_in,
    const half* __restrict__ v_in,
    uint8_t* __restrict__ k_cache_packed,
    uint8_t* __restrict__ v_cache_packed,
    float* __restrict__ k_scales,
    float* __restrict__ k_zeros,
    float* __restrict__ v_scales,
    float* __restrict__ v_zeros,
    const int64_t* __restrict__ slot_mapping,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t group_size) {
    const int tok_idx = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int64_t flat_slot = slot_mapping[tok_idx];
    if (flat_slot < 0) return;

    const int64_t phys_block = flat_slot / block_size;
    const int64_t block_offset = flat_slot % block_size;
    const int groups_per_head = (head_dim + group_size - 1) / group_size;
    const int packed_bytes = (head_dim + 1) / 2;

    const size_t in_base = (static_cast<size_t>(tok_idx) * num_kv_heads + kv_head) * head_dim;
    const size_t dst_slot =
        (static_cast<size_t>(phys_block) * block_size + block_offset) * num_kv_heads + kv_head;

    // One thread per quantization group (groups_per_head is typically 2 or 4 for head_dim=64/128)
    const int g = threadIdx.x;
    if (g >= groups_per_head) return;

    const int start = g * group_size;
    const int end = min(start + group_size, head_dim);

    auto quant_group = [&](const half* src, uint8_t* dst_packed, float* dst_scale, float* dst_zero) {
        float mn = FLT_MAX;
        float mx = -FLT_MAX;
        for (int d = start; d < end; ++d) {
            float val = __half2float(src[in_base + d]);
            mn = fminf(mn, val);
            mx = fmaxf(mx, val);
        }
        const float range = mx - mn;
        const float scale = (range > 1e-12f) ? (range / 15.0f) : 1.0f;
        const float inv_scale = (range > 1e-12f) ? (15.0f / range) : 0.0f;

        dst_scale[dst_slot * groups_per_head + g] = scale;
        dst_zero[dst_slot * groups_per_head + g] = mn;

        for (int d = start; d < end; d += 2) {
            float v0 = __half2float(src[in_base + d]);
            int q0 = __float2int_rn((v0 - mn) * inv_scale);
            q0 = max(0, min(15, q0));

            int q1 = 0;
            if (d + 1 < end) {
                float v1 = __half2float(src[in_base + d + 1]);
                q1 = __float2int_rn((v1 - mn) * inv_scale);
                q1 = max(0, min(15, q1));
            }
            dst_packed[dst_slot * packed_bytes + (d >> 1)] =
                static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    };

    quant_group(k_in, k_cache_packed, k_scales, k_zeros);
    quant_group(v_in, v_cache_packed, v_scales, v_zeros);
}

} // namespace

void launch_reshape_and_cache_int4(
    const half* k_in,
    const half* v_in,
    uint8_t* k_cache_packed,
    uint8_t* v_cache_packed,
    float* k_scales,
    float* k_zeros,
    float* v_scales,
    float* v_zeros,
    const int64_t* slot_mapping,
    int32_t num_tokens,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t group_size,
    cudaStream_t stream) {
    const int groups_per_head = (head_dim + group_size - 1) / group_size;
    dim3 grid(num_tokens, num_kv_heads);
    dim3 block(groups_per_head);
    reshape_and_cache_int4_kernel<<<grid, block, 0, stream>>>(
        k_in, v_in, k_cache_packed, v_cache_packed,
        k_scales, k_zeros, v_scales, v_zeros,
        slot_mapping, num_kv_heads, head_dim, block_size, group_size);
}

} // namespace rescueserve::cuda
