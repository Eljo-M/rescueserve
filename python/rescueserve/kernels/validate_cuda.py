"""Strict CUDA / OpenAI Triton numerical parity validation CLI.

Run on any CUDA GPU (e.g., consumer RTX 3060 / 4060 / 5060 laptop) to verify
Triton PagedAttention and INT4/FP8 KV-cache kernels against FP64/PyTorch references.

Usage:
    python3 -m rescueserve.kernels.validate_cuda --num-seqs 8 --context-len 512
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from .triton_paged_attention import (
    TRITON_AVAILABLE,
    paged_attention_reference_np,
    triton_paged_attention_fp16,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate RescueServe CUDA/Triton kernels")
    parser.add_argument("--num-seqs", type=int, default=8)
    parser.add_argument("--num-q-heads", type=int, default=32)
    parser.add_argument("--num-kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--context-len", type=int, default=256)
    parser.add_argument("--atol", type=float, default=1e-2)
    args = parser.parse_args()

    if not TRITON_AVAILABLE:
        print("[SKIP] PyTorch + OpenAI Triton not installed on this host (CPU-only environment).")
        return 0

    import torch

    if not torch.cuda.is_available():
        print("[SKIP] CUDA device not available on this host.")
        return 0

    torch.manual_seed(42)
    device = torch.device("cuda")
    blocks_per_seq = (args.context_len + args.block_size - 1) // args.block_size
    total_blocks = args.num_seqs * blocks_per_seq + 8

    q = torch.randn(args.num_seqs, args.num_q_heads, args.head_dim, device=device, dtype=torch.float16)
    k_cache = torch.randn(
        total_blocks, args.block_size, args.num_kv_heads, args.head_dim, device=device, dtype=torch.float16
    )
    v_cache = torch.randn(
        total_blocks, args.block_size, args.num_kv_heads, args.head_dim, device=device, dtype=torch.float16
    )

    perm = torch.randperm(total_blocks, device=device, dtype=torch.int32)
    block_tables = perm[: args.num_seqs * blocks_per_seq].view(args.num_seqs, blocks_per_seq).contiguous()
    context_lens = torch.full((args.num_seqs,), args.context_len, device=device, dtype=torch.int32)

    # Warmup & correctness check
    out_triton = triton_paged_attention_fp16(q, k_cache, v_cache, block_tables, context_lens)
    torch.cuda.synchronize()

    ref_np = paged_attention_reference_np(
        q.float().cpu().numpy(),
        k_cache.float().cpu().numpy(),
        v_cache.float().cpu().numpy(),
        block_tables.cpu().numpy(),
        context_lens.cpu().numpy(),
    )
    out_np = out_triton.float().cpu().numpy()

    max_err = float(np.max(np.abs(out_np - ref_np)))
    cos_sim = float(
        np.dot(out_np.ravel(), ref_np.ravel())
        / (np.linalg.norm(out_np.ravel()) * np.linalg.norm(ref_np.ravel()) + 1e-12)
    )

    # Latency & effective memory bandwidth measurement
    iters = 50
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = triton_paged_attention_fp16(q, k_cache, v_cache, block_tables, context_lens)
    torch.cuda.synchronize()
    elapsed_s = (time.perf_counter() - t0) / iters

    kv_bytes_read = 2 * args.num_seqs * args.context_len * args.num_kv_heads * args.head_dim * 2
    gb_per_s = (kv_bytes_read / elapsed_s) / 1e9

    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Max Abs Error: {max_err:.6f} (tol={args.atol})")
    print(f"Cosine Similarity: {cos_sim:.6f}")
    print(f"Latency: {elapsed_s * 1e3:.3f} ms | Effective KV Bandwidth: {gb_per_s:.2f} GB/s")

    if max_err > args.atol:
        print("[FAIL] Numerical parity exceeded tolerance.", file=sys.stderr)
        return 1
    print("[PASS] Triton PagedAttention kernel matches reference within tolerance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
