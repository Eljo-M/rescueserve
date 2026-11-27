#include "rescueserve/model.hpp"
#include "rescueserve/paged_attention.hpp"
#include "rescueserve/quant.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <random>
#include <stdexcept>

namespace rescueserve {

namespace {
constexpr uint32_t kRsvMagic = 0x56535252u; // "RRSV"
constexpr uint32_t kRsvVersion = 1u;
} // namespace

void rms_norm(
    std::span<const float> x,
    std::span<const float> weight,
    float eps,
    std::span<float> out) noexcept {
    const size_t n = x.size();
    float sum_sq = dot_f32(x, x);
    const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(n) + eps);
    for (size_t i = 0; i < n; ++i) {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

void apply_rope_inplace(
    std::span<float> vec,
    uint32_t num_heads,
    uint32_t head_dim,
    std::span<const float> cos_row,
    std::span<const float> sin_row) noexcept {
    const uint32_t half = head_dim / 2;
    for (uint32_t h = 0; h < num_heads; ++h) {
        float* head_ptr = vec.data() + static_cast<size_t>(h) * head_dim;
        for (uint32_t i = 0; i < half; ++i) {
            const float x0 = head_ptr[i];
            const float x1 = head_ptr[i + half];
            const float c = cos_row[i];
            const float s = sin_row[i];
            head_ptr[i] = x0 * c - x1 * s;
            head_ptr[i + half] = x0 * s + x1 * c;
        }
    }
}

void swiglu_inplace(std::span<float> gate, std::span<const float> up) noexcept {
    const size_t n = gate.size();
    for (size_t i = 0; i < n; ++i) {
        const float g = gate[i];
        const float silu = g / (1.0f + std::exp(-g));
        gate[i] = silu * up[i];
    }
}

void matvec_f32(
    std::span<const float> mat,
    std::span<const float> x,
    uint32_t rows,
    uint32_t cols,
    std::span<float> out) noexcept {
    for (uint32_t r = 0; r < rows; ++r) {
        const auto row_span = mat.subspan(static_cast<size_t>(r) * cols, cols);
        out[r] = dot_f32(row_span, x);
    }
}

TransformerModel::TransformerModel(const ModelConfig& cfg, uint64_t init_seed)
    : cfg_(cfg) {
    precompute_rope_tables();
    init_deterministic_weights(init_seed);
}

void TransformerModel::precompute_rope_tables() {
    const uint32_t half = cfg_.head_dim() / 2;
    rope_cos_.resize(static_cast<size_t>(cfg_.max_position_embeddings) * half);
    rope_sin_.resize(static_cast<size_t>(cfg_.max_position_embeddings) * half);

    std::vector<float> inv_freq(half);
    for (uint32_t i = 0; i < half; ++i) {
        inv_freq[i] = 1.0f / std::pow(cfg_.rope_theta, static_cast<float>(2 * i) / static_cast<float>(cfg_.head_dim()));
    }

    for (uint32_t pos = 0; pos < cfg_.max_position_embeddings; ++pos) {
        const size_t base = static_cast<size_t>(pos) * half;
        for (uint32_t i = 0; i < half; ++i) {
            const float angle = static_cast<float>(pos) * inv_freq[i];
            rope_cos_[base + i] = std::cos(angle);
            rope_sin_[base + i] = std::sin(angle);
        }
    }
}

void TransformerModel::init_deterministic_weights(uint64_t seed) {
    std::mt19937_64 rng(seed);
    const float scale = 1.0f / std::sqrt(static_cast<float>(cfg_.hidden_size));
    std::normal_distribution<float> dist(0.0f, scale);

    auto fill_rand = [&](std::vector<float>& v, size_t n) {
        v.resize(n);
        for (float& x : v) x = dist(rng);
    };

    const uint32_t h = cfg_.hidden_size;
    const uint32_t inter = cfg_.intermediate_size;
    const uint32_t kv_dim = cfg_.num_key_value_heads * cfg_.head_dim();

    fill_rand(embed_tokens_, static_cast<size_t>(cfg_.vocab_size) * h);
    final_norm_.assign(h, 1.0f);
    fill_rand(lm_head_, static_cast<size_t>(cfg_.vocab_size) * h);

    layers_.resize(cfg_.num_hidden_layers);
    for (auto& layer : layers_) {
        layer.input_layernorm.assign(h, 1.0f);
        layer.post_attn_layernorm.assign(h, 1.0f);
        fill_rand(layer.q_proj, static_cast<size_t>(h) * h);
        fill_rand(layer.k_proj, static_cast<size_t>(kv_dim) * h);
        fill_rand(layer.v_proj, static_cast<size_t>(kv_dim) * h);
        fill_rand(layer.o_proj, static_cast<size_t>(h) * h);
        fill_rand(layer.gate_proj, static_cast<size_t>(inter) * h);
        fill_rand(layer.up_proj, static_cast<size_t>(inter) * h);
        fill_rand(layer.down_proj, static_cast<size_t>(h) * inter);
    }
}

void TransformerModel::save_to_file(const std::string& path) const {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        throw std::runtime_error("Failed to open weight file for writing: " + path);
    }
    auto write_pod = [&](const auto& v) {
        ofs.write(reinterpret_cast<const char*>(&v), sizeof(v));
    };
    auto write_vec = [&](const std::vector<float>& v) {
        ofs.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    };

    write_pod(kRsvMagic);
    write_pod(kRsvVersion);
    write_pod(cfg_);
    write_vec(embed_tokens_);
    write_vec(final_norm_);
    write_vec(lm_head_);
    for (const auto& l : layers_) {
        write_vec(l.input_layernorm);
        write_vec(l.q_proj);
        write_vec(l.k_proj);
        write_vec(l.v_proj);
        write_vec(l.o_proj);
        write_vec(l.post_attn_layernorm);
        write_vec(l.gate_proj);
        write_vec(l.up_proj);
        write_vec(l.down_proj);
    }
}

TransformerModel TransformerModel::load_from_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Failed to open weight file for reading: " + path);
    }
    auto read_pod = [&](auto& v) {
        ifs.read(reinterpret_cast<char*>(&v), sizeof(v));
    };
    auto read_vec = [&](std::vector<float>& v) {
        ifs.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    };

    uint32_t magic = 0, version = 0;
    ModelConfig cfg{};
    read_pod(magic);
    read_pod(version);
    if (magic != kRsvMagic || version != kRsvVersion) {
        throw std::runtime_error("Invalid .rsv weight file header");
    }
    read_pod(cfg);

    TransformerModel model(cfg, 0);
    read_vec(model.embed_tokens_);
    read_vec(model.final_norm_);
    read_vec(model.lm_head_);
    for (auto& l : model.layers_) {
        read_vec(l.input_layernorm);
        read_vec(l.q_proj);
        read_vec(l.k_proj);
        read_vec(l.v_proj);
        read_vec(l.o_proj);
        read_vec(l.post_attn_layernorm);
        read_vec(l.gate_proj);
        read_vec(l.up_proj);
        read_vec(l.down_proj);
    }
    return model;
}

void TransformerModel::forward_token(
    int32_t token_id,
    uint32_t pos,
    KVCachePool& kv_cache,
    std::span<const uint32_t> block_table,
    std::span<float> logits_out) const {
    if (pos >= cfg_.max_position_embeddings) {
        throw std::out_of_range("Position exceeds max_position_embeddings");
    }
    const uint32_t safe_tok = static_cast<uint32_t>(token_id) % cfg_.vocab_size;
    const uint32_t h = cfg_.hidden_size;
    const uint32_t inter = cfg_.intermediate_size;
    const uint32_t head_dim = cfg_.head_dim();
    const uint32_t kv_dim = cfg_.num_key_value_heads * head_dim;
    const uint32_t half = head_dim / 2;

    std::vector<float> hidden(h);
    const size_t emb_base = static_cast<size_t>(safe_tok) * h;
    std::copy_n(embed_tokens_.data() + emb_base, h, hidden.data());

    std::vector<float> norm_buf(h);
    std::vector<float> q_buf(h);
    std::vector<float> k_buf(kv_dim);
    std::vector<float> v_buf(kv_dim);
    std::vector<float> attn_out(h);
    std::vector<float> proj_out(h);
    std::vector<float> gate_buf(inter);
    std::vector<float> up_buf(inter);

    const auto cos_row = std::span<const float>(rope_cos_.data() + static_cast<size_t>(pos) * half, half);
    const auto sin_row = std::span<const float>(rope_sin_.data() + static_cast<size_t>(pos) * half, half);

    const uint32_t block_size = kv_cache.block_size();
    const uint32_t logical_blk = pos / block_size;
    const uint32_t blk_offset = pos % block_size;
    const uint32_t phys_blk = block_table[logical_blk];

    for (uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
        const auto& w = layers_[l];

        // 1. Pre-attention RMSNorm + QKV projections
        rms_norm(hidden, w.input_layernorm, cfg_.rms_norm_eps, norm_buf);
        matvec_f32(w.q_proj, norm_buf, h, h, q_buf);
        matvec_f32(w.k_proj, norm_buf, kv_dim, h, k_buf);
        matvec_f32(w.v_proj, norm_buf, kv_dim, h, v_buf);

        // 2. Rotary Position Embeddings (RoPE)
        apply_rope_inplace(q_buf, cfg_.num_attention_heads, head_dim, cos_row, sin_row);
        apply_rope_inplace(k_buf, cfg_.num_key_value_heads, head_dim, cos_row, sin_row);

        // 3. Write quantized KV into paged physical slot
        kv_cache.write_token_kv(l, phys_blk, blk_offset, k_buf, v_buf);

        // 4. Block-table PagedAttention (online softmax + on-the-fly dequantization)
        paged_attention_decode_token(cfg_, kv_cache, l, q_buf, block_table, pos + 1, attn_out);

        // 5. Output projection + residual
        matvec_f32(w.o_proj, attn_out, h, h, proj_out);
        for (uint32_t i = 0; i < h; ++i) {
            hidden[i] += proj_out[i];
        }

        // 6. Post-attention RMSNorm + SwiGLU MLP + residual
        rms_norm(hidden, w.post_attn_layernorm, cfg_.rms_norm_eps, norm_buf);
        matvec_f32(w.gate_proj, norm_buf, inter, h, gate_buf);
        matvec_f32(w.up_proj, norm_buf, inter, h, up_buf);
        swiglu_inplace(gate_buf, up_buf);
        matvec_f32(w.down_proj, gate_buf, h, inter, proj_out);
        for (uint32_t i = 0; i < h; ++i) {
            hidden[i] += proj_out[i];
        }
    }

    // Final RMSNorm + LM Head
    rms_norm(hidden, final_norm_, cfg_.rms_norm_eps, norm_buf);
    matvec_f32(lm_head_, norm_buf, cfg_.vocab_size, h, logits_out);
}

uint64_t TransformerModel::forward_flops(uint32_t context_len) const noexcept {
    const uint64_t h = cfg_.hidden_size;
    const uint64_t inter = cfg_.intermediate_size;
    const uint64_t kv_dim = static_cast<uint64_t>(cfg_.num_key_value_heads) * cfg_.head_dim();
    const uint64_t qkv_o_flops = 2ULL * (h * h + 2ULL * kv_dim * h + h * h);
    const uint64_t mlp_flops = 2ULL * (3ULL * inter * h);
    const uint64_t attn_flops = 4ULL * static_cast<uint64_t>(cfg_.num_attention_heads) * cfg_.head_dim() * context_len;
    const uint64_t lm_head_flops = 2ULL * static_cast<uint64_t>(cfg_.vocab_size) * h;
    return cfg_.num_hidden_layers * (qkv_o_flops + mlp_flops + attn_flops) + lm_head_flops;
}

size_t TransformerModel::num_parameters() const noexcept {
    const size_t h = cfg_.hidden_size;
    const size_t inter = cfg_.intermediate_size;
    const size_t kv_dim = static_cast<size_t>(cfg_.num_key_value_heads) * cfg_.head_dim();
    const size_t per_layer = 2 * h + (h * h) + 2 * (kv_dim * h) + (h * h) + 3 * (inter * h);
    return 2 * static_cast<size_t>(cfg_.vocab_size) * h + h + cfg_.num_hidden_layers * per_layer;
}

} // namespace rescueserve
