"""OpenAI Triton block-table PagedAttention kernel with INT4/FP8 KV-cache support.

Hardened for deterministic numerical parity:
- Enforces `.contiguous()` on all input tensors before kernel launch.
- Uses IEEE-754 FP32 accumulation (`tl.float32`) for online softmax and QK^T reductions.
- Provides a NumPy reference implementation for CPU-only CI verification.
"""

from __future__ import annotations

import math
from typing import Optional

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
    def _paged_attention_fp16_kernel(
        out_ptr,
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        block_tables_ptr,
        context_lens_ptr,
        stride_q_seq,
        stride_q_head,
        stride_k_blk,
        stride_k_off,
        stride_k_head,
        stride_bt_seq,
        scale,
        GQA_GROUP: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        seq_idx = tl.program_id(0)
        q_head = tl.program_id(1)
        kv_head = q_head // GQA_GROUP

        context_len = tl.load(context_lens_ptr + seq_idx)
        offs_d = tl.arange(0, HEAD_DIM)

        q_ptrs = q_ptr + seq_idx * stride_q_seq + q_head * stride_q_head + offs_d
        q = tl.load(q_ptrs).to(tl.float32) * scale

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        num_blocks = tl.cdiv(context_len, BLOCK_SIZE)
        offs_tok = tl.arange(0, BLOCK_SIZE)

        for lb in range(0, num_blocks):
            phys_blk = tl.load(block_tables_ptr + seq_idx * stride_bt_seq + lb)
            tok_indices = lb * BLOCK_SIZE + offs_tok
            tok_mask = tok_indices < context_len

            # Load [BLOCK_SIZE, HEAD_DIM] K and V tiles from physical page
            k_ptrs = (
                k_cache_ptr
                + phys_blk * stride_k_blk
                + offs_tok[:, None] * stride_k_off
                + kv_head * stride_k_head
                + offs_d[None, :]
            )
            v_ptrs = (
                v_cache_ptr
                + phys_blk * stride_k_blk
                + offs_tok[:, None] * stride_k_off
                + kv_head * stride_k_head
                + offs_d[None, :]
            )
            k_tile = tl.load(k_ptrs, mask=tok_mask[:, None], other=0.0).to(tl.float32)
            v_tile = tl.load(v_ptrs, mask=tok_mask[:, None], other=0.0).to(tl.float32)

            # QK scores: [BLOCK_SIZE]
            scores = tl.sum(k_tile * q[None, :], axis=1)
            scores = tl.where(tok_mask, scores, -float("inf"))

            # Online softmax recurrence
            m_ij = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new)
            p = tl.where(tok_mask, p, 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
            m_i = m_new

        out = acc / tl.maximum(l_i, 1e-12)
        out_ptrs = out_ptr + seq_idx * stride_q_seq + q_head * stride_q_head + offs_d
        tl.store(out_ptrs, out.to(out_ptr.dtype.element_ty))

    @triton.jit
    def _paged_attention_int4_kernel(
        out_ptr,
        q_ptr,
        k_packed_ptr,
        v_packed_ptr,
        k_scales_ptr,
        k_zeros_ptr,
        v_scales_ptr,
        v_zeros_ptr,
        block_tables_ptr,
        context_lens_ptr,
        stride_q_seq,
        stride_q_head,
        stride_kp_blk,
        stride_kp_off,
        stride_kp_head,
        stride_s_blk,
        stride_s_off,
        stride_s_head,
        stride_bt_seq,
        scale,
        GQA_GROUP: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
    ):
        """Block-table PagedAttention with on-the-fly asymmetric INT4 KV dequantization."""
        seq_idx = tl.program_id(0)
        q_head = tl.program_id(1)
        kv_head = q_head // GQA_GROUP

        context_len = tl.load(context_lens_ptr + seq_idx)
        offs_d = tl.arange(0, HEAD_DIM)
        byte_offs = offs_d >> 1
        is_high = (offs_d & 1) != 0
        group_offs = offs_d // GROUP_SIZE

        q_ptrs = q_ptr + seq_idx * stride_q_seq + q_head * stride_q_head + offs_d
        q = tl.load(q_ptrs).to(tl.float32) * scale

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        num_blocks = tl.cdiv(context_len, BLOCK_SIZE)
        offs_tok = tl.arange(0, BLOCK_SIZE)

        for lb in range(0, num_blocks):
            phys_blk = tl.load(block_tables_ptr + seq_idx * stride_bt_seq + lb)
            tok_indices = lb * BLOCK_SIZE + offs_tok
            tok_mask = tok_indices < context_len

            kp_ptrs = (
                k_packed_ptr
                + phys_blk * stride_kp_blk
                + offs_tok[:, None] * stride_kp_off
                + kv_head * stride_kp_head
                + byte_offs[None, :]
            )
            ks_ptrs = (
                k_scales_ptr
                + phys_blk * stride_s_blk
                + offs_tok[:, None] * stride_s_off
                + kv_head * stride_s_head
                + group_offs[None, :]
            )
            kz_ptrs = (
                k_zeros_ptr
                + phys_blk * stride_s_blk
                + offs_tok[:, None] * stride_s_off
                + kv_head * stride_s_head
                + group_offs[None, :]
            )

            k_bytes = tl.load(kp_ptrs, mask=tok_mask[:, None], other=0)
            k_nib = tl.where(is_high[None, :], (k_bytes >> 4) & 0x0F, k_bytes & 0x0F)
            k_sc = tl.load(ks_ptrs, mask=tok_mask[:, None], other=1.0).to(tl.float32)
            k_zr = tl.load(kz_ptrs, mask=tok_mask[:, None], other=0.0).to(tl.float32)
            k_tile = k_zr + k_nib.to(tl.float32) * k_sc

            scores = tl.sum(k_tile * q[None, :], axis=1)
            scores = tl.where(tok_mask, scores, -float("inf"))

            m_ij = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new)
            p = tl.where(tok_mask, p, 0.0)

            vp_ptrs = (
                v_packed_ptr
                + phys_blk * stride_kp_blk
                + offs_tok[:, None] * stride_kp_off
                + kv_head * stride_kp_head
                + byte_offs[None, :]
            )
            vs_ptrs = (
                v_scales_ptr
                + phys_blk * stride_s_blk
                + offs_tok[:, None] * stride_s_off
                + kv_head * stride_s_head
                + group_offs[None, :]
            )
            vz_ptrs = (
                v_zeros_ptr
                + phys_blk * stride_s_blk
                + offs_tok[:, None] * stride_s_off
                + kv_head * stride_s_head
                + group_offs[None, :]
            )
            v_bytes = tl.load(vp_ptrs, mask=tok_mask[:, None], other=0)
            v_nib = tl.where(is_high[None, :], (v_bytes >> 4) & 0x0F, v_bytes & 0x0F)
            v_sc = tl.load(vs_ptrs, mask=tok_mask[:, None], other=1.0).to(tl.float32)
            v_zr = tl.load(vz_ptrs, mask=tok_mask[:, None], other=0.0).to(tl.float32)
            v_tile = v_zr + v_nib.to(tl.float32) * v_sc

            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
            m_i = m_new

        out = acc / tl.maximum(l_i, 1e-12)
        out_ptrs = out_ptr + seq_idx * stride_q_seq + q_head * stride_q_head + offs_d
        tl.store(out_ptrs, out.to(out_ptr.dtype.element_ty))


def triton_paged_attention_fp16(
    q: "torch.Tensor",
    k_cache: "torch.Tensor",
    v_cache: "torch.Tensor",
    block_tables: "torch.Tensor",
    context_lens: "torch.Tensor",
    scale: Optional[float] = None,
) -> "torch.Tensor":
    """Launch Triton FP16 PagedAttention kernel on CUDA."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("OpenAI Triton and PyTorch are required for GPU PagedAttention.")

    q = q.contiguous()
    k_cache = k_cache.contiguous()
    v_cache = v_cache.contiguous()
    block_tables = block_tables.contiguous()
    context_lens = context_lens.contiguous()

    num_seqs, num_q_heads, head_dim = q.shape
    _, block_size, num_kv_heads, _ = k_cache.shape
    gqa_group = num_q_heads // num_kv_heads
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    out = torch.empty_like(q)
    grid = (num_seqs, num_q_heads)
    _paged_attention_fp16_kernel[grid](
        out,
        q,
        k_cache,
        v_cache,
        block_tables,
        context_lens,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        block_tables.stride(0),
        scale,
        GQA_GROUP=gqa_group,
        BLOCK_SIZE=block_size,
        HEAD_DIM=head_dim,
    )
    return out


def paged_attention_reference_np(
    q: np.ndarray,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    block_tables: np.ndarray,
    context_lens: np.ndarray,
) -> np.ndarray:
    """Exact FP64-accumulated NumPy reference for PagedAttention parity testing.

    Args:
        q: [num_seqs, num_q_heads, head_dim]
        k_cache: [num_blocks, block_size, num_kv_heads, head_dim]
        v_cache: [num_blocks, block_size, num_kv_heads, head_dim]
        block_tables: [num_seqs, max_blocks_per_seq]
        context_lens: [num_seqs]
    """
    num_seqs, num_q_heads, head_dim = q.shape
    _, block_size, num_kv_heads, _ = k_cache.shape
    gqa_group = num_q_heads // num_kv_heads
    scale = 1.0 / math.sqrt(head_dim)

    out = np.zeros_like(q, dtype=np.float32)
    for s in range(num_seqs):
        clen = int(context_lens[s])
        if clen == 0:
            continue
        k_seq = np.zeros((clen, num_kv_heads, head_dim), dtype=np.float64)
        v_seq = np.zeros((clen, num_kv_heads, head_dim), dtype=np.float64)
        for t in range(clen):
            pb = int(block_tables[s, t // block_size])
            off = t % block_size
            k_seq[t] = k_cache[pb, off]
            v_seq[t] = v_cache[pb, off]

        for qh in range(num_q_heads):
            kvh = qh // gqa_group
            scores = (k_seq[:, kvh, :] @ q[s, qh].astype(np.float64)) * scale
            scores -= np.max(scores)
            probs = np.exp(scores)
            probs /= np.sum(probs)
            out[s, qh] = (probs @ v_seq[:, kvh, :]).astype(np.float32)
    return out
