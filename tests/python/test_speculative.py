"""Tests for speculative decoding exact parity and telemetry."""

import rescueserve as rs


def test_speculative_exact_greedy_match_and_smaller_draft():
    target_cfg = rs.ModelConfig()
    target_cfg.vocab_size = 256
    target_cfg.hidden_size = 64
    target_cfg.intermediate_size = 128
    target_cfg.num_hidden_layers = 4
    target_cfg.num_attention_heads = 4
    target_cfg.num_key_value_heads = 2

    ecfg = rs.EngineConfig()
    ecfg.block_size = 8
    ecfg.num_gpu_blocks = 64
    ecfg.kv_dtype = rs.KVCacheDType.FP16
    ecfg.enable_speculative = True
    ecfg.speculative_k = 4
    ecfg.seed = 123

    # Identical draft -> 100% acceptance and exact output match
    base = rs.RescueServeEngine(target_cfg, ecfg)
    spec_same = rs.RescueServeEngine(target_cfg, ecfg, target_cfg)

    sp = rs.SamplingParams()
    sp.max_new_tokens = 10
    sp.temperature = 0.0
    sp.eos_token_id = -1

    prompt = [1, 20, 30, 40, 50]
    base.submit_request(prompt, sp)
    base_out = base.run_to_completion()[0].output_tokens
    spec_res = spec_same.generate_speculative(prompt, sp)

    assert spec_res.output_tokens == base_out
    assert spec_same.metrics().speculative_stats.acceptance_rate() == 1.0

    # Smaller 2-layer draft model -> still matches exact greedy target output
    draft_cfg = rs.ModelConfig()
    draft_cfg.vocab_size = 256
    draft_cfg.hidden_size = 32
    draft_cfg.intermediate_size = 64
    draft_cfg.num_hidden_layers = 2
    draft_cfg.num_attention_heads = 2
    draft_cfg.num_key_value_heads = 1

    spec_small = rs.RescueServeEngine(target_cfg, ecfg, draft_cfg)
    spec_small_res = spec_small.generate_speculative(prompt, sp)
    assert spec_small_res.output_tokens == base_out
    assert spec_small.metrics().speculative_stats.total_steps >= 1
