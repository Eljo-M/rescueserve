"""Offline OpenAI-compatible FastAPI inference server backed by RescueServe C++20 engine."""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import (
    HAS_CPP_EXT,
    EngineConfig,
    KVCacheDType,
    ModelConfig,
    RescueServeEngine,
    SamplingParams,
)
from .tokenizer import OfflineByteTokenizer
from .triage import classify_and_format_prompt


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "rescueserve-local"
    messages: List[ChatMessage]
    max_tokens: int = Field(default=64, ge=1, le=1024)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    use_speculative: bool = False


class CompletionRequest(BaseModel):
    model: str = "rescueserve-local"
    prompt: str
    max_tokens: int = Field(default=64, ge=1, le=1024)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    use_speculative: bool = False


def create_app(
    kv_dtype: str = "INT4",
    enable_speculative: bool = True,
    num_blocks: int = 256,
) -> FastAPI:
    if not HAS_CPP_EXT:
        raise RuntimeError(
            "Native C++20 extension `_rescueserve_cpp` is not built. Run CMake build first."
        )

    dtype_map = {
        "FP16": KVCacheDType.FP16,
        "FP8_E4M3": KVCacheDType.FP8_E4M3,
        "INT4": KVCacheDType.INT4,
    }
    if kv_dtype.upper() not in dtype_map:
        raise ValueError(f"Unsupported kv_dtype: {kv_dtype}")

    model_cfg = ModelConfig()
    draft_cfg = None
    if enable_speculative:
        draft_cfg = ModelConfig()
        draft_cfg.num_hidden_layers = 2
        draft_cfg.hidden_size = 128
        draft_cfg.intermediate_size = 352
        draft_cfg.num_attention_heads = 4
        draft_cfg.num_key_value_heads = 2

    engine_cfg = EngineConfig()
    engine_cfg.kv_dtype = dtype_map[kv_dtype.upper()]
    engine_cfg.num_gpu_blocks = num_blocks
    engine_cfg.enable_prefix_caching = True
    engine_cfg.enable_speculative = enable_speculative

    engine = RescueServeEngine(model_cfg, engine_cfg, draft_cfg)
    tokenizer = OfflineByteTokenizer(vocab_size=model_cfg.vocab_size)

    app = FastAPI(
        title="RescueServe Offline Inference Engine",
        description="Air-gapped low-VRAM LLM serving with PagedAttention, INT4/FP8 KV compression, and speculative decoding.",
        version="0.1.0",
    )

    @app.get("/health")
    def health() -> Dict[str, Any]:
        m = engine.metrics()
        return {
            "status": "ok",
            "mode": "offline",
            "kv_dtype": kv_dtype.upper(),
            "kv_compression_ratio": round(m.kv_compression_ratio, 3),
            "free_blocks": m.block_stats.free_blocks,
            "total_blocks": m.block_stats.total_blocks,
        }

    @app.get("/v1/metrics")
    def metrics() -> Dict[str, Any]:
        m = engine.metrics()
        return {
            "total_steps": m.total_steps,
            "total_prefill_tokens": m.total_prefill_tokens,
            "total_decode_tokens": m.total_decode_tokens,
            "kv_cache_bytes": m.kv_cache_bytes,
            "kv_cache_fp16_equiv_bytes": m.kv_cache_fp16_equiv_bytes,
            "kv_compression_ratio": m.kv_compression_ratio,
            "block_stats": {
                "total_blocks": m.block_stats.total_blocks,
                "used_blocks": m.block_stats.used_blocks,
                "free_blocks": m.block_stats.free_blocks,
                "cached_prefix_blocks": m.block_stats.cached_prefix_blocks,
                "prefix_cache_hits": m.block_stats.prefix_cache_hits,
                "prefix_cache_misses": m.block_stats.prefix_cache_misses,
                "cow_copies": m.block_stats.cow_copies,
            },
            "speculative_stats": {
                "total_steps": m.speculative_stats.total_steps,
                "total_draft_tokens": m.speculative_stats.total_draft_tokens,
                "total_accepted_tokens": m.speculative_stats.total_accepted_tokens,
                "acceptance_rate": m.speculative_stats.acceptance_rate(),
                "mean_tokens_per_step": m.speculative_stats.mean_tokens_per_step(),
            },
        }

    @app.post("/v1/completions")
    def completions(req: CompletionRequest) -> Dict[str, Any]:
        triage = classify_and_format_prompt(req.prompt)
        prompt_ids = tokenizer.encode(triage.formatted_prompt)
        sampling = SamplingParams()
        sampling.max_new_tokens = req.max_tokens
        sampling.temperature = req.temperature
        sampling.top_p = req.top_p
        sampling.eos_token_id = tokenizer.EOS_ID

        if req.use_speculative and enable_speculative:
            result = engine.generate_speculative(prompt_ids, sampling)
        else:
            seq_id = engine.submit_request(prompt_ids, sampling, triage.priority)
            all_results = engine.run_to_completion()
            matched = [r for r in all_results if r.seq_id == seq_id]
            if not matched:
                raise HTTPException(status_code=500, detail="Sequence execution failed.")
            result = matched[-1]

        text = tokenizer.decode(result.output_tokens)
        return {
            "id": f"cmpl-{uuid.uuid4().hex[:12]}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": req.model,
            "triage": {"priority": triage.priority_label, "domain": triage.domain},
            "choices": [{"index": 0, "text": text, "finish_reason": "length"}],
            "usage": {
                "prompt_tokens": len(result.prompt_tokens),
                "completion_tokens": len(result.output_tokens),
                "total_tokens": len(result.prompt_tokens) + len(result.output_tokens),
                "ttft_ms": round(result.ttft_ms, 3),
                "decode_tokens_per_sec": round(result.decode_tokens_per_sec, 2),
            },
        }

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest) -> Dict[str, Any]:
        if not req.messages:
            raise HTTPException(status_code=400, detail="messages must not be empty")
        user_text = "\n".join(f"{m.role}: {m.content}" for m in req.messages)
        comp = completions(
            CompletionRequest(
                model=req.model,
                prompt=user_text,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                use_speculative=req.use_speculative,
            )
        )
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": comp["created"],
            "model": req.model,
            "triage": comp["triage"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": comp["choices"][0]["text"]},
                    "finish_reason": comp["choices"][0]["finish_reason"],
                }
            ],
            "usage": comp["usage"],
        }

    return app
