"""OpenAI Triton fused INT4 / FP8 KV-cache quantization kernels + NumPy reference."""

from __future__ import annotations

from typing import Tuple

import numpy as np

try:
    import torch
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    @triton.jit
    def _quantize_int4_group_kernel(
        x_ptr,
        packed_ptr,
        scales_ptr,
        zeros_ptr,
        n_elements,
        GROUP_SIZE: tl.constexpr,
    ):
        """Quantize a contiguous 1D view into asymmetric 4-bit nibbles (2 values/byte)."""
        pid = tl.program_id(0)
        group_start = pid * GROUP_SIZE
        offs = group_start + tl.arange(0, GROUP_SIZE)
        mask = offs < n_elements

        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        mn = tl.min(tl.where(mask, x, float("inf")), axis=0)
        mx = tl.max(tl.where(mask, x, -float("inf")), axis=0)
        rng = mx - mn
        scale = tl.where(rng > 1e-12, rng / 15.0, 1.0)
        inv_scale = tl.where(rng > 1e-12, 15.0 / rng, 0.0)

        tl.store(scales_ptr + pid, scale)
        tl.store(zeros_ptr + pid, mn)

        q = tl.extra.cuda.libdevice.rintf((x - mn) * inv_scale).to(tl.int32)
        q = tl.maximum(0, tl.minimum(15, q))

        # Pack even/odd pairs
        half_offs = tl.arange(0, GROUP_SIZE // 2)
        even_idx = group_start + 2 * half_offs
        odd_idx = even_idx + 1
        even_q = tl.load(x_ptr + even_idx, mask=even_idx < n_elements, other=mn).to(tl.float32)
        odd_q = tl.load(x_ptr + odd_idx, mask=odd_idx < n_elements, other=mn).to(tl.float32)

        q0 = tl.maximum(0, tl.minimum(15, tl.extra.cuda.libdevice.rintf((even_q - mn) * inv_scale).to(tl.int32)))
        q1 = tl.maximum(0, tl.minimum(15, tl.extra.cuda.libdevice.rintf((odd_q - mn) * inv_scale).to(tl.int32)))
        packed = ((q0 & 0x0F) | ((q1 & 0x0F) << 4)).to(tl.uint8)
        tl.store(packed_ptr + pid * (GROUP_SIZE // 2) + half_offs, packed, mask=even_idx < n_elements)


def reference_int4_quant_dequant_np(
    x: np.ndarray, group_size: int = 32
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """NumPy reference for asymmetric per-group INT4 quantization + dequantization."""
    flat = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    n = flat.size
    num_groups = (n + group_size - 1) // group_size
    packed = np.zeros((n + 1) // 2, dtype=np.uint8)
    scales = np.zeros(num_groups, dtype=np.float32)
    zeros = np.zeros(num_groups, dtype=np.float32)
    recon = np.zeros_like(flat)

    for g in range(num_groups):
        s = g * group_size
        e = min(s + group_size, n)
        seg = flat[s:e]
        mn = float(np.min(seg))
        mx = float(np.max(seg))
        rng = mx - mn
        scale = rng / 15.0 if rng > 1e-12 else 1.0
        inv_scale = 15.0 / rng if rng > 1e-12 else 0.0
        scales[g] = scale
        zeros[g] = mn
        q = np.clip(np.rint((seg - mn) * inv_scale), 0, 15).astype(np.uint8)
        for idx, val in enumerate(q):
            abs_i = s + idx
            if abs_i % 2 == 0:
                packed[abs_i >> 1] |= val & 0x0F
            else:
                packed[abs_i >> 1] |= (val & 0x0F) << 4
        recon[s:e] = mn + q.astype(np.float32) * scale

    return packed, scales, zeros, recon.reshape(x.shape)
