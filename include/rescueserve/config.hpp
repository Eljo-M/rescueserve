#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace rescueserve {

enum class KVCacheDType : uint8_t {
    FP16 = 0,     // 2 bytes / element (stored as IEEE 754 binary16)
    FP8_E4M3 = 1, // 1 byte / element (E4M3fn + per-block scale)
    INT4 = 2      // 0.5 bytes / element (4-bit symmetric/asymmetric per-group)
};

constexpr const char* kv_dtype_name(KVCacheDType dtype) noexcept {
    switch (dtype) {
        case KVCacheDType::FP16: return "FP16";
        case KVCacheDType::FP8_E4M3: return "FP8_E4M3";
        case KVCacheDType::INT4: return "INT4";
    }
    return "UNKNOWN";
}

enum class RequestPriority : uint8_t {
    ROUTINE = 0,   // General rural clinic / logistics queries
    URGENT = 1,    // Supply chain routing, shelter capacity, power restoration
    CRITICAL = 2   // Emergency medical triage, disaster response
};

struct ModelConfig {
    uint32_t vocab_size = 2048;
    uint32_t hidden_size = 256;
    uint32_t intermediate_size = 704;
    uint32_t num_hidden_layers = 4;
    uint32_t num_attention_heads = 8;
    uint32_t num_key_value_heads = 4; // Grouped-Query Attention (GQA)
    uint32_t max_position_embeddings = 2048;
    float rms_norm_eps = 1e-5f;
    float rope_theta = 10000.0f;

    constexpr uint32_t head_dim() const noexcept {
        return hidden_size / num_attention_heads;
    }
    constexpr uint32_t gqa_group_size() const noexcept {
        return num_attention_heads / num_key_value_heads;
    }

    // Preset matching Llama-3.2-1B geometry (for memory/roofline planning)
    static constexpr ModelConfig llama_1b_geometry() noexcept {
        return ModelConfig{
            .vocab_size = 128256,
            .hidden_size = 2048,
            .intermediate_size = 8192,
            .num_hidden_layers = 16,
            .num_attention_heads = 32,
            .num_key_value_heads = 8,
            .max_position_embeddings = 8192,
            .rms_norm_eps = 1e-5f,
            .rope_theta = 500000.0f
        };
    }

    // Preset matching Llama-3.2-3B geometry
    static constexpr ModelConfig llama_3b_geometry() noexcept {
        return ModelConfig{
            .vocab_size = 128256,
            .hidden_size = 3072,
            .intermediate_size = 8192,
            .num_hidden_layers = 28,
            .num_attention_heads = 24,
            .num_key_value_heads = 8,
            .max_position_embeddings = 8192,
            .rms_norm_eps = 1e-5f,
            .rope_theta = 500000.0f
        };
    }
};

struct EngineConfig {
    uint32_t block_size = 16;          // Tokens per physical KV-cache page
    uint32_t num_gpu_blocks = 256;     // Physical KV blocks in pool
    uint32_t max_batch_size = 16;      // Max active concurrent sequences
    uint32_t max_batch_tokens = 512;   // Token budget per iteration (chunked prefill + decode)
    uint32_t kv_quant_group_size = 32; // Group size for INT4/FP8 quantization
    KVCacheDType kv_dtype = KVCacheDType::INT4;
    bool enable_prefix_caching = true;
    bool enable_speculative = false;
    uint32_t speculative_k = 4;        // Draft lookahead steps gamma
    uint64_t seed = 42;
};

struct SamplingParams {
    uint32_t max_new_tokens = 64;
    float temperature = 0.0f; // 0.0 = greedy
    float top_p = 1.0f;
    uint32_t top_k = 0;
    int32_t eos_token_id = 2;
};

} // namespace rescueserve
