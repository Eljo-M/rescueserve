#pragma once

#include "rescueserve/config.hpp"
#include "rescueserve/kv_cache.hpp"
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace rescueserve {

struct LayerWeights {
    std::vector<float> input_layernorm;       // [hidden_size]
    std::vector<float> q_proj;                // [hidden_size, hidden_size]
    std::vector<float> k_proj;                // [num_kv_heads * head_dim, hidden_size]
    std::vector<float> v_proj;                // [num_kv_heads * head_dim, hidden_size]
    std::vector<float> o_proj;                // [hidden_size, hidden_size]
    std::vector<float> post_attn_layernorm;   // [hidden_size]
    std::vector<float> gate_proj;             // [intermediate_size, hidden_size]
    std::vector<float> up_proj;               // [intermediate_size, hidden_size]
    std::vector<float> down_proj;             // [hidden_size, intermediate_size]
};

// Transformer decoder implementing Llama-3 / Qwen-2.5 architecture:
// RMSNorm + RoPE + Grouped-Query PagedAttention + SwiGLU MLP + LM Head.
class TransformerModel {
public:
    explicit TransformerModel(const ModelConfig& cfg, uint64_t init_seed = 42);

    // Loads weights from compact offline binary format (.rsv)
    static TransformerModel load_from_file(const std::string& path);
    void save_to_file(const std::string& path) const;

    // Runs forward pass for one token at `pos`, updating KVCachePool at (phys_block, block_offset),
    // attending over `block_table` for context_len = pos + 1, and writing logits [vocab_size].
    void forward_token(
        int32_t token_id,
        uint32_t pos,
        KVCachePool& kv_cache,
        std::span<const uint32_t> block_table,
        std::span<float> logits_out) const;

    // Computes theoretical FLOPs for a single forward token at `context_len` (for roofline profiling)
    uint64_t forward_flops(uint32_t context_len) const noexcept;

    // Computes total parameter count and raw weight bytes (FP32 / INT4 weight-only estimate)
    size_t num_parameters() const noexcept;
    size_t weight_bytes_fp32() const noexcept { return num_parameters() * sizeof(float); }
    size_t weight_bytes_int4_est() const noexcept { return num_parameters() / 2; }

    const ModelConfig& config() const noexcept { return cfg_; }

private:
    void init_deterministic_weights(uint64_t seed);
    void precompute_rope_tables();

    ModelConfig cfg_;
    std::vector<float> embed_tokens_; // [vocab_size, hidden_size]
    std::vector<LayerWeights> layers_;
    std::vector<float> final_norm_;   // [hidden_size]
    std::vector<float> lm_head_;      // [vocab_size, hidden_size]

    // Precomputed RoPE cos/sin tables: [max_position_embeddings, head_dim / 2]
    std::vector<float> rope_cos_;
    std::vector<float> rope_sin_;
};

// Standalone math primitives (exposed for unit testing & benchmarks)
void rms_norm(
    std::span<const float> x,
    std::span<const float> weight,
    float eps,
    std::span<float> out) noexcept;

void apply_rope_inplace(
    std::span<float> vec, // [num_heads * head_dim]
    uint32_t num_heads,
    uint32_t head_dim,
    std::span<const float> cos_row,
    std::span<const float> sin_row) noexcept;

void swiglu_inplace(
    std::span<float> gate,
    std::span<const float> up) noexcept;

void matvec_f32(
    std::span<const float> mat, // [rows, cols] row-major
    std::span<const float> x,   // [cols]
    uint32_t rows,
    uint32_t cols,
    std::span<float> out) noexcept;

} // namespace rescueserve
