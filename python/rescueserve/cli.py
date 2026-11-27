"""Command-line interface for RescueServe offline inference engine."""

from __future__ import annotations

import argparse
import sys

from . import HAS_CPP_EXT, EngineConfig, KVCacheDType, ModelConfig, RescueServeEngine


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="rescueserve",
        description="RescueServe: Offline Low-VRAM Inference Engine for Disaster & Rural Response",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Start local air-gapped OpenAI-compatible API server")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8000)
    serve_p.add_argument("--kv-dtype", choices=["FP16", "FP8_E4M3", "INT4"], default="INT4")
    serve_p.add_argument("--no-speculative", action="store_true")

    sub.add_parser("info", help="Print engine build configuration and KV-cache compression metrics")

    args = parser.parse_args()

    if args.command == "info":
        print(f"RescueServe C++20 native extension loaded: {HAS_CPP_EXT}")
        if HAS_CPP_EXT:
            mcfg = ModelConfig()
            for name, dt in [
                ("FP16", KVCacheDType.FP16),
                ("FP8_E4M3", KVCacheDType.FP8_E4M3),
                ("INT4", KVCacheDType.INT4),
            ]:
                ecfg = EngineConfig()
                ecfg.kv_dtype = dt
                eng = RescueServeEngine(mcfg, ecfg)
                m = eng.metrics()
                print(
                    f"  KV {name:8s}: {m.kv_cache_bytes / 1024:.1f} KiB "
                    f"(vs FP16 {m.kv_cache_fp16_equiv_bytes / 1024:.1f} KiB, "
                    f"{m.kv_compression_ratio:.2f}x compression)"
                )
        return 0

    if args.command == "serve":
        import uvicorn

        from .server import create_app

        app = create_app(
            kv_dtype=args.kv_dtype,
            enable_speculative=not args.no_speculative,
        )
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
