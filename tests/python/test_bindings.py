"""End-to-end tests for RescueServe C++20 pybind11 bindings."""

import rescueserve as rs


def test_engine_continuous_batching_and_prefix_cache():
    assert rs.HAS_CPP_EXT, "Native C++20 extension must be built"

    mcfg = rs.ModelConfig()
    mcfg.vocab_size = 300
    mcfg.hidden_size = 64
    mcfg.intermediate_size = 128
    mcfg.num_hidden_layers = 2
    mcfg.num_attention_heads = 4
    mcfg.num_key_value_heads = 2

    ecfg = rs.EngineConfig()
    ecfg.block_size = 8
    ecfg.num_gpu_blocks = 64
    ecfg.max_batch_size = 4
    ecfg.kv_dtype = rs.KVCacheDType.INT4
    ecfg.enable_prefix_caching = True

    engine = rs.RescueServeEngine(mcfg, ecfg)
    sp = rs.SamplingParams()
    sp.max_new_tokens = 8
    sp.temperature = 0.0
    sp.eos_token_id = -1

    shared_prefix = [1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
    engine.submit_request(shared_prefix + [50, 51], sp, rs.RequestPriority.CRITICAL)
    res1 = engine.run_to_completion()
    assert len(res1) == 1
    assert len(res1[0].output_tokens) == 8

    # Second request with identical 16-token prefix should trigger prefix cache hits
    engine.submit_request(shared_prefix + [60, 61], sp, rs.RequestPriority.URGENT)
    res2 = engine.run_to_completion()
    assert len(res2) == 2

    metrics = engine.metrics()
    assert metrics.block_stats.prefix_cache_hits >= 2
    assert metrics.kv_compression_ratio >= 2.0
    assert metrics.block_stats.used_blocks == 0
