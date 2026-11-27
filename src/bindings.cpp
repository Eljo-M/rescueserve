#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "rescueserve/block_manager.hpp"
#include "rescueserve/config.hpp"
#include "rescueserve/engine.hpp"
#include "rescueserve/kv_cache.hpp"
#include "rescueserve/model.hpp"
#include "rescueserve/paged_attention.hpp"
#include "rescueserve/quant.hpp"
#include "rescueserve/speculative.hpp"

namespace py = pybind11;
using namespace rescueserve;

PYBIND11_MODULE(_rescueserve_cpp, m) {
    m.doc() = "RescueServe C++20 offline low-VRAM inference engine native bindings";

    py::enum_<KVCacheDType>(m, "KVCacheDType")
        .value("FP16", KVCacheDType::FP16)
        .value("FP8_E4M3", KVCacheDType::FP8_E4M3)
        .value("INT4", KVCacheDType::INT4)
        .export_values();

    py::enum_<RequestPriority>(m, "RequestPriority")
        .value("ROUTINE", RequestPriority::ROUTINE)
        .value("URGENT", RequestPriority::URGENT)
        .value("CRITICAL", RequestPriority::CRITICAL)
        .export_values();

    py::class_<ModelConfig>(m, "ModelConfig")
        .def(py::init<>())
        .def_readwrite("vocab_size", &ModelConfig::vocab_size)
        .def_readwrite("hidden_size", &ModelConfig::hidden_size)
        .def_readwrite("intermediate_size", &ModelConfig::intermediate_size)
        .def_readwrite("num_hidden_layers", &ModelConfig::num_hidden_layers)
        .def_readwrite("num_attention_heads", &ModelConfig::num_attention_heads)
        .def_readwrite("num_key_value_heads", &ModelConfig::num_key_value_heads)
        .def_readwrite("max_position_embeddings", &ModelConfig::max_position_embeddings)
        .def_readwrite("rms_norm_eps", &ModelConfig::rms_norm_eps)
        .def_readwrite("rope_theta", &ModelConfig::rope_theta)
        .def("head_dim", &ModelConfig::head_dim)
        .def("gqa_group_size", &ModelConfig::gqa_group_size)
        .def_static("llama_1b_geometry", &ModelConfig::llama_1b_geometry)
        .def_static("llama_3b_geometry", &ModelConfig::llama_3b_geometry);

    py::class_<EngineConfig>(m, "EngineConfig")
        .def(py::init<>())
        .def_readwrite("block_size", &EngineConfig::block_size)
        .def_readwrite("num_gpu_blocks", &EngineConfig::num_gpu_blocks)
        .def_readwrite("max_batch_size", &EngineConfig::max_batch_size)
        .def_readwrite("max_batch_tokens", &EngineConfig::max_batch_tokens)
        .def_readwrite("kv_quant_group_size", &EngineConfig::kv_quant_group_size)
        .def_readwrite("kv_dtype", &EngineConfig::kv_dtype)
        .def_readwrite("enable_prefix_caching", &EngineConfig::enable_prefix_caching)
        .def_readwrite("enable_speculative", &EngineConfig::enable_speculative)
        .def_readwrite("speculative_k", &EngineConfig::speculative_k)
        .def_readwrite("seed", &EngineConfig::seed);

    py::class_<SamplingParams>(m, "SamplingParams")
        .def(py::init<>())
        .def_readwrite("max_new_tokens", &SamplingParams::max_new_tokens)
        .def_readwrite("temperature", &SamplingParams::temperature)
        .def_readwrite("top_p", &SamplingParams::top_p)
        .def_readwrite("top_k", &SamplingParams::top_k)
        .def_readwrite("eos_token_id", &SamplingParams::eos_token_id);

    py::class_<BlockManagerStats>(m, "BlockManagerStats")
        .def_readonly("total_blocks", &BlockManagerStats::total_blocks)
        .def_readonly("used_blocks", &BlockManagerStats::used_blocks)
        .def_readonly("free_blocks", &BlockManagerStats::free_blocks)
        .def_readonly("cached_prefix_blocks", &BlockManagerStats::cached_prefix_blocks)
        .def_readonly("prefix_cache_hits", &BlockManagerStats::prefix_cache_hits)
        .def_readonly("prefix_cache_misses", &BlockManagerStats::prefix_cache_misses)
        .def_readonly("cow_copies", &BlockManagerStats::cow_copies);

    py::class_<SpeculativeStats>(m, "SpeculativeStats")
        .def_readonly("total_draft_tokens", &SpeculativeStats::total_draft_tokens)
        .def_readonly("total_accepted_tokens", &SpeculativeStats::total_accepted_tokens)
        .def_readonly("total_steps", &SpeculativeStats::total_steps)
        .def_readonly("total_emitted_tokens", &SpeculativeStats::total_emitted_tokens)
        .def("acceptance_rate", &SpeculativeStats::acceptance_rate)
        .def("mean_tokens_per_step", &SpeculativeStats::mean_tokens_per_step);

    py::class_<GenerationResult>(m, "GenerationResult")
        .def_readonly("seq_id", &GenerationResult::seq_id)
        .def_readonly("prompt_tokens", &GenerationResult::prompt_tokens)
        .def_readonly("output_tokens", &GenerationResult::output_tokens)
        .def_readonly("ttft_ms", &GenerationResult::ttft_ms)
        .def_readonly("total_latency_ms", &GenerationResult::total_latency_ms)
        .def_readonly("decode_tokens_per_sec", &GenerationResult::decode_tokens_per_sec);

    py::class_<EngineMetrics>(m, "EngineMetrics")
        .def_readonly("total_steps", &EngineMetrics::total_steps)
        .def_readonly("total_prefill_tokens", &EngineMetrics::total_prefill_tokens)
        .def_readonly("total_decode_tokens", &EngineMetrics::total_decode_tokens)
        .def_readonly("kv_cache_bytes", &EngineMetrics::kv_cache_bytes)
        .def_readonly("kv_cache_fp16_equiv_bytes", &EngineMetrics::kv_cache_fp16_equiv_bytes)
        .def_readonly("kv_compression_ratio", &EngineMetrics::kv_compression_ratio)
        .def_readonly("block_stats", &EngineMetrics::block_stats)
        .def_readonly("speculative_stats", &EngineMetrics::speculative_stats);

    py::class_<RescueServeEngine>(m, "RescueServeEngine")
        .def(py::init([](const ModelConfig& model_cfg,
                         const EngineConfig& engine_cfg,
                         std::optional<ModelConfig> draft_cfg) {
                 return std::make_unique<RescueServeEngine>(
                     model_cfg, engine_cfg, draft_cfg ? &(*draft_cfg) : nullptr);
             }),
             py::arg("model_cfg"),
             py::arg("engine_cfg"),
             py::arg("draft_cfg") = std::nullopt)
        .def("submit_request", &RescueServeEngine::submit_request,
             py::arg("prompt_tokens"),
             py::arg("sampling") = SamplingParams{},
             py::arg("priority") = RequestPriority::ROUTINE)
        .def("step", &RescueServeEngine::step)
        .def("run_to_completion", &RescueServeEngine::run_to_completion)
        .def("generate_speculative", &RescueServeEngine::generate_speculative,
             py::arg("prompt_tokens"),
             py::arg("sampling") = SamplingParams{})
        .def("metrics", &RescueServeEngine::metrics)
        .def("forward_flops", [](const RescueServeEngine& self, uint32_t context_len) {
            return self.model().forward_flops(context_len);
        })
        .def("num_parameters", [](const RescueServeEngine& self) {
            return self.model().num_parameters();
        });

    // Expose quantization round-trip helpers for Python accuracy/retention benchmarks
    m.def("roundtrip_kv_quant", [](py::array_t<float, py::array::c_style | py::array::forcecast> arr,
                                   KVCacheDType dtype,
                                   uint32_t group_size) {
        auto buf = arr.request();
        const size_t n = static_cast<size_t>(buf.size);
        const float* src_ptr = static_cast<const float*>(buf.ptr);
        std::span<const float> src(src_ptr, n);

        py::array_t<float> out(buf.shape);
        auto out_buf = out.request();
        std::span<float> dst(static_cast<float*>(out_buf.ptr), n);

        const size_t num_groups = (n + group_size - 1) / group_size;
        if (dtype == KVCacheDType::FP16) {
            for (size_t i = 0; i < n; ++i) {
                dst[i] = fp16_to_float(float_to_fp16(src[i]));
            }
        } else if (dtype == KVCacheDType::FP8_E4M3) {
            std::vector<uint8_t> codes(n);
            std::vector<float> scales(num_groups);
            quantize_fp8_e4m3(src, codes, scales, group_size);
            dequantize_fp8_e4m3(codes, scales, dst, group_size);
        } else {
            std::vector<uint8_t> packed((n + 1) / 2);
            std::vector<float> scales(num_groups);
            std::vector<float> zeros(num_groups);
            quantize_int4_asym(src, packed, scales, zeros, group_size);
            dequantize_int4_asym(packed, scales, zeros, dst, group_size);
        }
        return out;
    }, py::arg("arr"), py::arg("dtype"), py::arg("group_size") = 32);
}
