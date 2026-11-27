"""Tests for INT4/FP8 KV-cache compression accuracy retention and kernel parity."""

import numpy as np
import rescueserve as rs
from rescueserve.kernels.triton_kv_quant import reference_int4_quant_dequant_np
from rescueserve.kernels.triton_paged_attention import paged_attention_reference_np


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def test_kv_quant_accuracy_retention():
    rng = np.random.default_rng(42)
    kv = rng.standard_normal((16, 128), dtype=np.float32)

    recon_fp16 = rs.roundtrip_kv_quant(kv, rs.KVCacheDType.FP16, group_size=32)
    recon_fp8 = rs.roundtrip_kv_quant(kv, rs.KVCacheDType.FP8_E4M3, group_size=32)
    recon_int4 = rs.roundtrip_kv_quant(kv, rs.KVCacheDType.INT4, group_size=32)

    assert _cosine(kv, recon_fp16) > 0.99999
    assert _cosine(kv, recon_fp8) > 0.997
    assert _cosine(kv, recon_int4) > 0.990

    # Verify C++20 INT4 codec matches NumPy reference bit-for-bit
    _, _, _, np_recon = reference_int4_quant_dequant_np(kv, group_size=32)
    assert np.max(np.abs(recon_int4 - np_recon)) < 1e-5


def test_kv_memory_compression_ratios():
    mcfg = rs.ModelConfig()
    mcfg.hidden_size = 256
    mcfg.num_attention_heads = 4
    mcfg.num_key_value_heads = 2  # head_dim = 64

    bytes_by_dtype = {}
    for dt in (rs.KVCacheDType.FP16, rs.KVCacheDType.FP8_E4M3, rs.KVCacheDType.INT4):
        ecfg = rs.EngineConfig()
        ecfg.kv_dtype = dt
        ecfg.kv_quant_group_size = 32
        eng = rs.RescueServeEngine(mcfg, ecfg)
        bytes_by_dtype[dt] = eng.metrics().kv_cache_bytes

    assert bytes_by_dtype[rs.KVCacheDType.FP8_E4M3] < bytes_by_dtype[rs.KVCacheDType.FP16]
    assert bytes_by_dtype[rs.KVCacheDType.INT4] < bytes_by_dtype[rs.KVCacheDType.FP8_E4M3]


def test_paged_attention_numpy_reference_shapes():
    rng = np.random.default_rng(7)
    q = rng.standard_normal((2, 8, 32)).astype(np.float32)
    k = rng.standard_normal((10, 4, 2, 32)).astype(np.float32)
    v = rng.standard_normal((10, 4, 2, 32)).astype(np.float32)
    bt = np.array([[5, 1, 8], [2, 9, 0]], dtype=np.int32)
    clens = np.array([10, 7], dtype=np.int32)

    out = paged_attention_reference_np(q, k, v, bt, clens)
    assert out.shape == q.shape
    assert np.all(np.isfinite(out))
