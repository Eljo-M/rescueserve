#include "rescueserve/block_manager.hpp"
#include "rescueserve/config.hpp"
#include "rescueserve/engine.hpp"
#include "rescueserve/kv_cache.hpp"
#include "rescueserve/model.hpp"
#include "rescueserve/paged_attention.hpp"
#include "rescueserve/quant.hpp"
#include "rescueserve/scheduler.hpp"
#include "rescueserve/speculative.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace rescueserve;

#define RS_CHECK(cond)                                                                         \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " -> " #cond << "\n";     \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

static double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

static void test_quantization_codecs() {
    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(0.0f, 1.5f);

    const size_t n = 128;
    const uint32_t group_size = 32;
    std::vector<float> src(n), q_vec(n);
    for (size_t i = 0; i < n; ++i) {
        src[i] = dist(rng);
        q_vec[i] = dist(rng);
    }

    // 1. FP16 round-trip
    std::vector<uint16_t> fp16_buf(n);
    std::vector<float> fp16_recon(n);
    for (size_t i = 0; i < n; ++i) {
        fp16_buf[i] = float_to_fp16(src[i]);
        fp16_recon[i] = fp16_to_float(fp16_buf[i]);
    }
    RS_CHECK(cosine_similarity(src, fp16_recon) > 0.99999);

    // 2. FP8 E4M3fn round-trip + fused dot parity
    std::vector<uint8_t> fp8_buf(n);
    std::vector<float> fp8_scales(n / group_size);
    std::vector<float> fp8_recon(n);
    quantize_fp8_e4m3(src, fp8_buf, fp8_scales, group_size);
    dequantize_fp8_e4m3(fp8_buf, fp8_scales, fp8_recon, group_size);
    RS_CHECK(cosine_similarity(src, fp8_recon) > 0.997);

    const float fused_fp8_dot = dot_f32_fp8_e4m3(q_vec, fp8_buf, fp8_scales, group_size);
    const float ref_fp8_dot = dot_f32(q_vec, fp8_recon);
    RS_CHECK(std::fabs(fused_fp8_dot - ref_fp8_dot) < 1e-4f);

    // 3. Asymmetric INT4 round-trip + fused dot parity
    std::vector<uint8_t> int4_buf(n / 2);
    std::vector<float> int4_scales(n / group_size);
    std::vector<float> int4_zeros(n / group_size);
    std::vector<float> int4_recon(n);
    quantize_int4_asym(src, int4_buf, int4_scales, int4_zeros, group_size);
    dequantize_int4_asym(int4_buf, int4_scales, int4_zeros, int4_recon, group_size);
    RS_CHECK(cosine_similarity(src, int4_recon) > 0.990);

    const float fused_int4_dot = dot_f32_int4_asym(q_vec, int4_buf, int4_scales, int4_zeros, group_size);
    const float ref_int4_dot = dot_f32(q_vec, int4_recon);
    RS_CHECK(std::fabs(fused_int4_dot - ref_int4_dot) < 1e-4f);

    std::cout << "[PASS] test_quantization_codecs\n";
}

static void test_block_manager_cow_and_prefix_cache() {
    BlockTableManager mgr(32, 4, true);

    std::vector<int32_t> prompt_a = {10, 20, 30, 40, 50, 60, 70, 80, 90}; // 2 full blocks + 1 partial
    RS_CHECK(mgr.allocate_sequence(1, prompt_a));
    mgr.cache_full_blocks(1, prompt_a);

    // Sequence 2 shares the same 2 full prefix blocks
    std::vector<int32_t> prompt_b = {10, 20, 30, 40, 50, 60, 70, 80, 99};
    RS_CHECK(mgr.allocate_sequence(2, prompt_b));
    const auto& bt1 = mgr.get_block_table(1);
    const auto& bt2 = mgr.get_block_table(2);
    RS_CHECK(bt1[0] == bt2[0]);
    RS_CHECK(bt1[1] == bt2[1]);
    RS_CHECK(bt1[2] != bt2[2]);
    RS_CHECK(mgr.stats().prefix_cache_hits == 2);

    // Fork sequence 1 -> sequence 3 (CoW)
    RS_CHECK(mgr.fork_sequence(1, 3));
    RS_CHECK(mgr.get_block_table(1).back() == mgr.get_block_table(3).back());
    auto cow = mgr.ensure_writable_tail(3);
    RS_CHECK(cow.has_value());
    RS_CHECK(cow->first != cow->second);
    RS_CHECK(mgr.get_block_table(1).back() != mgr.get_block_table(3).back());
    RS_CHECK(mgr.stats().cow_copies == 1);

    mgr.free_sequence(1);
    mgr.free_sequence(2);
    mgr.free_sequence(3);
    RS_CHECK(mgr.num_free_blocks() == 32);

    std::cout << "[PASS] test_block_manager_cow_and_prefix_cache\n";
}

static void test_paged_attention_parity() {
    ModelConfig mcfg{};
    mcfg.hidden_size = 128;
    mcfg.num_hidden_layers = 1;
    mcfg.num_attention_heads = 4;
    mcfg.num_key_value_heads = 2; // GQA 2:1, head_dim = 32

    EngineConfig ecfg{};
    ecfg.block_size = 4;
    ecfg.num_gpu_blocks = 16;
    ecfg.kv_dtype = KVCacheDType::FP16;

    KVCachePool kv(mcfg, ecfg);

    // Randomized non-contiguous physical block table for context_len = 11 (3 logical blocks)
    std::vector<uint32_t> block_table = {9, 2, 13};
    const uint32_t context_len = 11;
    const uint32_t head_dim = mcfg.head_dim();
    const uint32_t kv_dim = mcfg.num_key_value_heads * head_dim;

    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 0.7f);

    std::vector<std::vector<float>> all_k(context_len, std::vector<float>(kv_dim));
    std::vector<std::vector<float>> all_v(context_len, std::vector<float>(kv_dim));

    for (uint32_t t = 0; t < context_len; ++t) {
        for (uint32_t i = 0; i < kv_dim; ++i) {
            all_k[t][i] = dist(rng);
            all_v[t][i] = dist(rng);
        }
        kv.write_token_kv(0, block_table[t / ecfg.block_size], t % ecfg.block_size, all_k[t], all_v[t]);
    }

    std::vector<float> query(mcfg.hidden_size);
    for (float& x : query) x = dist(rng);

    std::vector<float> paged_out(mcfg.hidden_size, 0.0f);
    paged_attention_decode_token(mcfg, kv, 0, query, block_table, context_len, paged_out);

    // Naive dense FP64 reference
    std::vector<float> ref_out(mcfg.hidden_size, 0.0f);
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    for (uint32_t qh = 0; qh < mcfg.num_attention_heads; ++qh) {
        const uint32_t kvh = qh / mcfg.gqa_group_size();
        std::vector<double> scores(context_len);
        double max_s = -1e30;
        for (uint32_t t = 0; t < context_len; ++t) {
            double s = 0.0;
            for (uint32_t d = 0; d < head_dim; ++d) {
                s += static_cast<double>(query[qh * head_dim + d]) * all_k[t][kvh * head_dim + d];
            }
            scores[t] = s * scale;
            max_s = std::max(max_s, scores[t]);
        }
        double sum_exp = 0.0;
        for (double& s : scores) {
            s = std::exp(s - max_s);
            sum_exp += s;
        }
        for (uint32_t d = 0; d < head_dim; ++d) {
            double acc = 0.0;
            for (uint32_t t = 0; t < context_len; ++t) {
                acc += (scores[t] / sum_exp) * all_v[t][kvh * head_dim + d];
            }
            ref_out[qh * head_dim + d] = static_cast<float>(acc);
        }
    }

    double max_err = 0.0;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        max_err = std::max(max_err, static_cast<double>(std::fabs(paged_out[i] - ref_out[i])));
    }
    RS_CHECK(max_err < 2e-3);
    std::cout << "[PASS] test_paged_attention_parity (max_err=" << max_err << ")\n";
}

static void test_continuous_batching_priority_and_weights_io() {
    ModelConfig mcfg{};
    mcfg.vocab_size = 256;
    mcfg.hidden_size = 64;
    mcfg.intermediate_size = 128;
    mcfg.num_hidden_layers = 2;
    mcfg.num_attention_heads = 4;
    mcfg.num_key_value_heads = 2;

    EngineConfig ecfg{};
    ecfg.block_size = 8;
    ecfg.num_gpu_blocks = 64;
    ecfg.max_batch_size = 2;
    ecfg.max_batch_tokens = 32;
    ecfg.kv_dtype = KVCacheDType::INT4;

    RescueServeEngine engine(mcfg, ecfg);

    SamplingParams sp{};
    sp.max_new_tokens = 6;
    sp.temperature = 0.0f;
    sp.eos_token_id = -1;

    uint64_t r_routine = engine.submit_request({1, 20, 21, 22, 23}, sp, RequestPriority::ROUTINE);
    uint64_t r_urgent = engine.submit_request({1, 30, 31, 32, 33}, sp, RequestPriority::URGENT);
    uint64_t r_critical = engine.submit_request({1, 40, 41, 42, 43}, sp, RequestPriority::CRITICAL);
    RS_CHECK(r_routine == 1 && r_urgent == 2 && r_critical == 3);

    auto results = engine.run_to_completion();
    RS_CHECK(results.size() == 3);
    for (const auto& r : results) {
        RS_CHECK(r.output_tokens.size() == 6);
    }

    auto m = engine.metrics();
    RS_CHECK(m.kv_compression_ratio >= 2.0);
    RS_CHECK(m.block_stats.used_blocks == 0); // All blocks freed after completion

    // Test .rsv binary save/load round-trip
    const std::string tmp_path = (std::filesystem::temp_directory_path() / "rescueserve_test.rsv").string();
    engine.model().save_to_file(tmp_path);
    auto reloaded = TransformerModel::load_from_file(tmp_path);
    RS_CHECK(reloaded.num_parameters() == engine.model().num_parameters());
    std::filesystem::remove(tmp_path);

    std::cout << "[PASS] test_continuous_batching_priority_and_weights_io (compression="
              << m.kv_compression_ratio << "x)\n";
}

static void test_speculative_decoding_exact_parity() {
    ModelConfig mcfg{};
    mcfg.vocab_size = 256;
    mcfg.hidden_size = 64;
    mcfg.intermediate_size = 128;
    mcfg.num_hidden_layers = 2;
    mcfg.num_attention_heads = 4;
    mcfg.num_key_value_heads = 2;

    EngineConfig ecfg{};
    ecfg.block_size = 8;
    ecfg.num_gpu_blocks = 64;
    ecfg.kv_dtype = KVCacheDType::FP16;
    ecfg.enable_speculative = true;
    ecfg.speculative_k = 4;
    ecfg.seed = 99;

    // Pair target with identical draft model -> greedy acceptance rate MUST be 100%
    // and generated tokens MUST match standard autoregressive decoding bit-for-bit.
    RescueServeEngine spec_engine(mcfg, ecfg, &mcfg);
    RescueServeEngine base_engine(mcfg, ecfg);

    SamplingParams sp{};
    sp.max_new_tokens = 12;
    sp.temperature = 0.0f;
    sp.eos_token_id = -1;

    std::vector<int32_t> prompt = {1, 17, 42, 88, 12, 5};
    base_engine.submit_request(prompt, sp);
    auto base_res = base_engine.run_to_completion().front();
    auto spec_res = spec_engine.generate_speculative(prompt, sp);

    RS_CHECK(base_res.output_tokens == spec_res.output_tokens);
    const auto spec_stats = spec_engine.metrics().speculative_stats;
    RS_CHECK(spec_stats.acceptance_rate() > 0.999);
    RS_CHECK(spec_stats.mean_tokens_per_step() >= 4.5);

    std::cout << "[PASS] test_speculative_decoding_exact_parity (accept_rate="
              << spec_stats.acceptance_rate() << ", tok/step="
              << spec_stats.mean_tokens_per_step() << ")\n";
}

int main() {
    test_quantization_codecs();
    test_block_manager_cow_and_prefix_cache();
    test_paged_attention_parity();
    test_continuous_batching_priority_and_weights_io();
    test_speculative_decoding_exact_parity();
    std::cout << "ALL C++20 TESTS PASSED.\n";
    return 0;
}
