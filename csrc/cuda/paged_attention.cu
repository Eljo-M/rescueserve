#include "paged_attention.cuh"

#include <cmath>
#include <cfloat>

namespace rescueserve::cuda {

namespace {

constexpr int kWarpSize = 32;

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

// Software FP8 E4M3fn decode for Ampere/Ada/Hopper portability (sm_80+)
__device__ __forceinline__ float decode_fp8_e4m3(uint8_t bits) {
    const uint32_t sign = (bits >> 7) & 1u;
    const uint32_t exp = (bits >> 3) & 0xFu;
    const uint32_t mant = bits & 0x7u;
    float val = 0.0f;
    if (exp == 0) {
        val = ldexpf(static_cast<float>(mant) * 0.125f, -6);
    } else {
        val = ldexpf(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    }
    return sign ? -val : val;
}

// Each CTA handles one (seq_idx, q_head_idx).
// Threads collaborate across `head_dim` (1 warp per head for head_dim <= 128 via striding)
// using online softmax (m, l) to avoid O(context_len) shared memory allocation.
template <KVDType DTYPE>
__global__ void paged_attention_v1_kernel(
    half* __restrict__ out,
    const half* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ k_scales,
    const float* __restrict__ k_zeros,
    const float* __restrict__ v_scales,
    const float* __restrict__ v_zeros,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ context_lens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t max_num_blocks_per_seq,
    int32_t group_size,
    float scale) {
    const int seq_idx = blockIdx.x;
    const int q_head = blockIdx.y;
    const int lane = threadIdx.x; // 0..31 (single warp per head)

    const int context_len = context_lens[seq_idx];
    if (context_len <= 0) return;

    const int gqa_group = num_q_heads / num_kv_heads;
    const int kv_head = q_head / gqa_group;
    const int groups_per_head = (head_dim + group_size - 1) / group_size;
    const int packed_bytes = (head_dim + 1) / 2;

    const half* q_ptr = q + (static_cast<size_t>(seq_idx) * num_q_heads + q_head) * head_dim;
    half* out_ptr = out + (static_cast<size_t>(seq_idx) * num_q_heads + q_head) * head_dim;
    const int32_t* seq_block_table = block_tables + static_cast<size_t>(seq_idx) * max_num_blocks_per_seq;

    // Cache query registers (supports head_dim up to 128 with 4 floats per lane)
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int elems_per_lane = (head_dim + kWarpSize - 1) / kWarpSize;

    for (int e = 0; e < elems_per_lane; ++e) {
        const int d = lane + e * kWarpSize;
        if (d < head_dim) {
            q_reg[e] = __half2float(q_ptr[d]) * scale;
        }
    }

    float m_running = -FLT_MAX;
    float l_running = 0.0f;

    const int num_logical_blocks = (context_len + block_size - 1) / block_size;
    for (int lb = 0; lb < num_logical_blocks; ++lb) {
        const int phys_block = seq_block_table[lb];
        const int tokens_in_block = min(block_size, context_len - lb * block_size);

        for (int off = 0; off < tokens_in_block; ++off) {
            const size_t slot =
                ((static_cast<size_t>(phys_block) * block_size + off) * num_kv_heads + kv_head);

            // 1. Compute Q . K with on-the-fly dequantization
            float partial_dot = 0.0f;
            for (int e = 0; e < elems_per_lane; ++e) {
                const int d = lane + e * kWarpSize;
                if (d < head_dim) {
                    float k_val = 0.0f;
                    if constexpr (DTYPE == KVDType::FP16) {
                        const half* k_fp16 = reinterpret_cast<const half*>(k_cache);
                        k_val = __half2float(k_fp16[slot * head_dim + d]);
                    } else if constexpr (DTYPE == KVDType::FP8_E4M3) {
                        const int g = d / group_size;
                        const uint8_t code = k_cache[slot * head_dim + d];
                        k_val = decode_fp8_e4m3(code) * k_scales[slot * groups_per_head + g];
                    } else {
                        const int g = d / group_size;
                        const uint8_t byte = k_cache[slot * packed_bytes + (d >> 1)];
                        const uint8_t q4 = (d & 1) ? (byte >> 4) : (byte & 0x0Fu);
                        k_val = k_zeros[slot * groups_per_head + g] +
                                static_cast<float>(q4) * k_scales[slot * groups_per_head + g];
                    }
                    partial_dot += q_reg[e] * k_val;
                }
            }

            float qk = warp_reduce_sum(partial_dot);
            qk = __shfl_sync(0xFFFFFFFFu, qk, 0);

            // 2. Online softmax update
            const float m_new = fmaxf(m_running, qk);
            const float rescale = (l_running > 0.0f) ? expf(m_running - m_new) : 0.0f;
            const float weight = expf(qk - m_new);

            // 3. Rescale accumulator & accumulate weighted V
            for (int e = 0; e < elems_per_lane; ++e) {
                const int d = lane + e * kWarpSize;
                if (d < head_dim) {
                    float v_val = 0.0f;
                    if constexpr (DTYPE == KVDType::FP16) {
                        const half* v_fp16 = reinterpret_cast<const half*>(v_cache);
                        v_val = __half2float(v_fp16[slot * head_dim + d]);
                    } else if constexpr (DTYPE == KVDType::FP8_E4M3) {
                        const int g = d / group_size;
                        const uint8_t code = v_cache[slot * head_dim + d];
                        v_val = decode_fp8_e4m3(code) * v_scales[slot * groups_per_head + g];
                    } else {
                        const int g = d / group_size;
                        const uint8_t byte = v_cache[slot * packed_bytes + (d >> 1)];
                        const uint8_t q4 = (d & 1) ? (byte >> 4) : (byte & 0x0Fu);
                        v_val = v_zeros[slot * groups_per_head + g] +
                                static_cast<float>(q4) * v_scales[slot * groups_per_head + g];
                    }
                    acc_reg[e] = acc_reg[e] * rescale + weight * v_val;
                }
            }
            l_running = l_running * rescale + weight;
            m_running = m_new;
        }
    }

    const float inv_l = (l_running > 0.0f) ? (1.0f / l_running) : 0.0f;
    for (int e = 0; e < elems_per_lane; ++e) {
        const int d = lane + e * kWarpSize;
        if (d < head_dim) {
            out_ptr[d] = __float2half(acc_reg[e] * inv_l);
        }
    }
}

} // namespace

void launch_paged_attention_v1(
    half* out,
    const half* q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* k_scales,
    const float* k_zeros,
    const float* v_scales,
    const float* v_zeros,
    const int32_t* block_tables,
    const int32_t* context_lens,
    int32_t num_seqs,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t max_num_blocks_per_seq,
    int32_t group_size,
    float scale,
    KVDType kv_dtype,
    cudaStream_t stream) {
    dim3 grid(num_seqs, num_q_heads);
    dim3 block(kWarpSize);

    switch (kv_dtype) {
        case KVDType::FP16:
            paged_attention_v1_kernel<KVDType::FP16><<<grid, block, 0, stream>>>(
                out, q, k_cache, v_cache, k_scales, k_zeros, v_scales, v_zeros,
                block_tables, context_lens, num_q_heads, num_kv_heads, head_dim,
                block_size, max_num_blocks_per_seq, group_size, scale);
            break;
        case KVDType::FP8_E4M3:
            paged_attention_v1_kernel<KVDType::FP8_E4M3><<<grid, block, 0, stream>>>(
                out, q, k_cache, v_cache, k_scales, k_zeros, v_scales, v_zeros,
                block_tables, context_lens, num_q_heads, num_kv_heads, head_dim,
                block_size, max_num_blocks_per_seq, group_size, scale);
            break;
        case KVDType::INT4_ASYM:
            paged_attention_v1_kernel<KVDType::INT4_ASYM><<<grid, block, 0, stream>>>(
                out, q, k_cache, v_cache, k_scales, k_zeros, v_scales, v_zeros,
                block_tables, context_lens, num_q_heads, num_kv_heads, head_dim,
                block_size, max_num_blocks_per_seq, group_size, scale);
            break;
    }
}

} // namespace rescueserve::cuda
