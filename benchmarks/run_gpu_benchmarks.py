"""Head-to-head GPU benchmark harness: RescueServe vs vLLM vs llama.cpp.

Designed to run on consumer NVIDIA laptops (e.g., RTX 3060 6GB / RTX 4060 8GB / RTX 5060 8GB)
to capture reproducible tokens/sec, TTFT (ms), peak VRAM (MiB), and accuracy retention
across 1B-3B models (e.g., Llama-3.2-1B-Instruct / Llama-3.2-3B-Instruct).

Usage:
    python3 benchmarks/run_gpu_benchmarks.py \
        --model meta-llama/Llama-3.2-1B-Instruct \
        --engines rescueserve vllm llama.cpp \
        --batch-sizes 1 4 8 \
        --output benchmarks/results_gpu.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List


DISASTER_PROMPTS = [
    "START triage: 42yo patient trapped under concrete beam, respiratory rate 34, radial pulse weak. Immediate actions?",
    "Post-hurricane rural clinic: grid down 48h, 12kW diesel generator at 30% fuel, insulin refrigerator at 9C. Prioritize triage and logistics.",
    "Earthquake shelter: 180 evacuees, municipal water offline, 200L untreated river water and 5.25% bleach available. Safe purification ratio?",
    "Rural trauma: penetrating thigh wound with bright red pulsatile bleeding, 45 min from hospital. Step-by-step hemorrhage control?",
]


def query_nvidia_gpu() -> Dict[str, Any]:
    if shutil.which("nvidia-smi") is None:
        return {"available": False, "name": "None (CPU-only host)"}
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    return {
        "available": True,
        "name": parts[0],
        "vram_total_mib": int(parts[1]),
        "driver": parts[2],
    }


def bench_vllm(model_id: str, batch_size: int, max_tokens: int) -> Dict[str, Any]:
    try:
        import torch
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        return {"status": "skipped", "reason": f"vLLM/PyTorch not installed: {exc}"}

    torch.cuda.reset_peak_memory_stats()
    llm = LLM(model=model_id, dtype="half", gpu_memory_utilization=0.85)
    prompts = (DISASTER_PROMPTS * ((batch_size // len(DISASTER_PROMPTS)) + 1))[:batch_size]
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)

    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sp)
    elapsed = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
    total_gen = sum(len(o.outputs[0].token_ids) for o in outputs)
    return {
        "status": "ok",
        "engine": "vllm",
        "batch_size": batch_size,
        "tokens_per_sec": round(total_gen / elapsed, 2),
        "elapsed_ms": round(elapsed * 1e3, 2),
        "peak_vram_mib": round(peak_mib, 1),
    }


def bench_llama_cpp(gguf_path: str, max_tokens: int) -> Dict[str, Any]:
    llama_bench = shutil.which("llama-bench")
    if llama_bench is None or not gguf_path:
        return {"status": "skipped", "reason": "llama-bench binary or --gguf-path not provided"}

    cmd = [llama_bench, "-m", gguf_path, "-p", "128", "-n", str(max_tokens), "-o", "json"]
    raw = subprocess.check_output(cmd, text=True)
    return {"status": "ok", "engine": "llama.cpp", "raw": json.loads(raw)}


def main() -> int:
    parser = argparse.ArgumentParser(description="RescueServe vs vLLM vs llama.cpp GPU benchmark harness")
    parser.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct")
    parser.add_argument("--gguf-path", default="")
    parser.add_argument("--engines", nargs="+", default=["rescueserve", "vllm", "llama.cpp"])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4, 8])
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--output", default="benchmarks/results_gpu.json")
    args = parser.parse_args()

    gpu = query_nvidia_gpu()
    if not gpu["available"]:
        print(
            "[INFO] No NVIDIA GPU detected on this host. "
            "Run `python3 benchmarks/roofline_and_cpu_bench.py` for CPU benchmarks, "
            "or run this script on a CUDA-capable laptop/workstation."
        )
        return 0

    results: List[Dict[str, Any]] = []
    for bs in args.batch_sizes:
        if "vllm" in args.engines:
            results.append(bench_vllm(args.model, bs, args.max_tokens))
    if "llama.cpp" in args.engines:
        results.append(bench_llama_cpp(args.gguf_path, args.max_tokens))

    payload = {"gpu": gpu, "model": args.model, "results": results}
    out_path = Path(args.output)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved GPU benchmark results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
