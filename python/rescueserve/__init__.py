"""RescueServe: Offline Low-VRAM Inference Engine for Disaster & Rural Response."""

from __future__ import annotations

__version__ = "0.1.0"

try:
    from . import _rescueserve_cpp as _cpp
    from ._rescueserve_cpp import (
        BlockManagerStats,
        EngineConfig,
        EngineMetrics,
        GenerationResult,
        KVCacheDType,
        ModelConfig,
        RequestPriority,
        RescueServeEngine,
        SamplingParams,
        SpeculativeStats,
        roundtrip_kv_quant,
    )

    HAS_CPP_EXT = True
except ImportError:  # pragma: no cover
    _cpp = None
    HAS_CPP_EXT = False

__all__ = [
    "__version__",
    "HAS_CPP_EXT",
    "BlockManagerStats",
    "EngineConfig",
    "EngineMetrics",
    "GenerationResult",
    "KVCacheDType",
    "ModelConfig",
    "RequestPriority",
    "RescueServeEngine",
    "SamplingParams",
    "SpeculativeStats",
    "roundtrip_kv_quant",
]
