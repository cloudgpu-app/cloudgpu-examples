"""Pure-Python LLM VRAM estimator matching https://cloudgpu.app/gpu-vram-calculator."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

PRECISION_BITS: Dict[str, float] = {
    "FP16 / BF16 (16-bit)": 16.0,
    "FP8 (8-bit)": 8.0,
    "INT8 (8-bit)": 8.0,
    "INT4 / AWQ / GPTQ / Q4 (4-bit)": 4.0,
}

GPU_CATALOG = [
    {"name": "RTX 3090", "vram_gb": 24, "path": "/rent-rtx-3090"},
    {"name": "RTX 4090", "vram_gb": 24, "path": "/rent-rtx-4090"},
    {"name": "RTX 5090", "vram_gb": 32, "path": "/rent-rtx-5090"},
    {"name": "RTX 4090 48GB", "vram_gb": 48, "path": "/rent-rtx-4090-48gb"},
    {"name": "L40S", "vram_gb": 48, "path": "/rent-l40s"},
    {"name": "A100 80GB", "vram_gb": 80, "path": "/rent-a100-80gb"},
    {"name": "H100", "vram_gb": 80, "path": "/rent-h100"},
    {"name": "H200", "vram_gb": 141, "path": "/rent-h200"},
    {"name": "B200", "vram_gb": 192, "path": "/rent-b200"},
]

UTM = "?utm_source=huggingface&utm_medium=github&utm_campaign=v4"


@dataclass(frozen=True)
class VramEstimate:
    model_name: str
    slug: str
    weights_gb: float
    kv_cache_gb: float
    overhead_gb: float
    total_gb: float
    fits: List[Dict[str, object]]


def load_models(path: Path | None = None) -> List[Dict[str, object]]:
    target = path or (Path(__file__).parent / "models.json")
    return json.loads(target.read_text(encoding="utf-8"))


def per_token_kv_bytes(model: Dict[str, object], fp8_kv: bool = False) -> float:
    """Return KV cache bytes per token for one sequence at FP16 (or FP8 when fp8_kv=True)."""
    bytes_per_elem = 1.0 if fp8_kv else 2.0
    layers = int(model["num_hidden_layers"])
    if model.get("kv_type") == "mla":
        # Multi-head Latent Attention (DeepSeek-R1/V3, Kimi K2): stores compressed latent + RoPE key
        kv_dim = int(model["kv_lora_rank"]) + int(model["qk_rope_head_dim"])
        return layers * kv_dim * bytes_per_elem
    kv_heads = int(model["num_key_value_heads"])
    head_dim = int(model["head_dim"])
    # 2 tensors (K and V) per layer
    return 2.0 * layers * kv_heads * head_dim * bytes_per_elem


def estimate_vram(
    model: Dict[str, object],
    bits_per_param: float,
    context_length: int,
    concurrency: int = 1,
    fp8_kv: bool = False,
) -> VramEstimate:
    if bits_per_param <= 0:
        raise ValueError("bits_per_param must be > 0")
    if context_length < 1:
        raise ValueError("context_length must be >= 1")
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")

    # Formula consistent with cloudgpu.app/gpu-vram-calculator:
    # weights = params * bits / 8; overhead = 1 GB + 5% of weights
    weights_gb = float(model["params_b"]) * bits_per_param / 8.0
    kv_bytes = per_token_kv_bytes(model, fp8_kv=fp8_kv) * context_length * concurrency
    kv_cache_gb = kv_bytes / (1024.0 ** 3)
    overhead_gb = 1.0 + 0.05 * weights_gb
    total_gb = weights_gb + kv_cache_gb + overhead_gb

    fits: List[Dict[str, object]] = []
    for gpu in GPU_CATALOG:
        vram = int(gpu["vram_gb"])
        for count in (1, 2, 4, 8):
            cap = vram * count
            if cap >= total_gb:
                headroom_gb = cap - total_gb
                fits.append(
                    {
                        "gpu": f"{count}x {gpu['name']}" if count > 1 else gpu["name"],
                        "total_vram_gb": cap,
                        "headroom_gb": round(headroom_gb, 2),
                        "url": f"https://cloudgpu.app{gpu['path']}{UTM}",
                    }
                )
                break

    return VramEstimate(
        model_name=str(model["name"]),
        slug=str(model["slug"]),
        weights_gb=round(weights_gb, 2),
        kv_cache_gb=round(kv_cache_gb, 2),
        overhead_gb=round(overhead_gb, 2),
        total_gb=round(total_gb, 2),
        fits=fits,
    )


def filter_models_by_vram(
    models: List[Dict[str, object]],
    max_vram_gb: float,
    bits_per_param: float = 4.0,
    context_length: int = 8192,
    concurrency: int = 1,
    fp8_kv: bool = False,
) -> List[VramEstimate]:
    """Return all models whose estimated total VRAM fits within max_vram_gb, sorted by total_gb descending."""
    if max_vram_gb <= 0:
        raise ValueError("max_vram_gb must be > 0")
    results: List[VramEstimate] = []
    for m in models:
        est = estimate_vram(
            m,
            bits_per_param=bits_per_param,
            context_length=context_length,
            concurrency=concurrency,
            fp8_kv=fp8_kv,
        )
        if est.total_gb <= max_vram_gb:
            results.append(est)
    results.sort(key=lambda e: e.total_gb, reverse=True)
    return results


def compare_precisions(
    model: Dict[str, object],
    context_length: int = 8192,
    concurrency: int = 1,
    fp8_kv: bool = False,
) -> List[Dict[str, object]]:
    """Compare VRAM estimates across standard quantization precisions for one model."""
    rows: List[Dict[str, object]] = []
    seen_bits: set[float] = set()
    for label, bits in PRECISION_BITS.items():
        if bits in seen_bits:
            continue
        seen_bits.add(bits)
        est = estimate_vram(
            model,
            bits_per_param=bits,
            context_length=context_length,
            concurrency=concurrency,
            fp8_kv=fp8_kv,
        )
        rows.append(
            {
                "precision": label,
                "bits_per_param": bits,
                "weights_gb": est.weights_gb,
                "kv_cache_gb": est.kv_cache_gb,
                "overhead_gb": est.overhead_gb,
                "total_gb": est.total_gb,
                "recommended_gpu": est.fits[0]["gpu"] if est.fits else "exceeds 8x B200",
            }
        )
    return rows


def max_context_for_vram(
    model: Dict[str, object],
    max_vram_gb: float,
    bits_per_param: float = 4.0,
    concurrency: int = 1,
    fp8_kv: bool = False,
) -> Dict[str, object]:
    """Return the maximum per-sequence context length (tokens) that fits within max_vram_gb."""
    if max_vram_gb <= 0:
        raise ValueError("max_vram_gb must be > 0")
    if bits_per_param <= 0:
        raise ValueError("bits_per_param must be > 0")
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")

    weights_gb = float(model["params_b"]) * bits_per_param / 8.0
    overhead_gb = 1.0 + 0.05 * weights_gb
    remaining_gb = max_vram_gb - weights_gb - overhead_gb
    kv_bytes_per_token = per_token_kv_bytes(model, fp8_kv=fp8_kv) * concurrency

    if remaining_gb <= 0 or kv_bytes_per_token <= 0:
        max_tokens = 0
        kv_budget_gb = 0.0
    else:
        max_tokens = int((remaining_gb * (1024.0 ** 3)) // kv_bytes_per_token)
        kv_budget_gb = round(remaining_gb, 2)

    return {
        "model": str(model["name"]),
        "slug": str(model["slug"]),
        "max_vram_gb": round(max_vram_gb, 2),
        "bits_per_param": bits_per_param,
        "concurrency": concurrency,
        "fp8_kv": fp8_kv,
        "weights_gb": round(weights_gb, 2),
        "overhead_gb": round(overhead_gb, 2),
        "kv_budget_gb": kv_budget_gb,
        "max_context_tokens": max_tokens,
    }


def _build_arg_parser():
    import argparse

    parser = argparse.ArgumentParser(
        description="Estimate LLM VRAM (weights + KV cache + overhead) for 100 models."
    )
    parser.add_argument("--list-models", action="store_true", help="List available model slugs and exit")
    parser.add_argument("--model", type=str, help="Model slug (e.g. qwen3-32b, llama-3-3-70b, deepseek-r1)")
    parser.add_argument("--fit-vram", type=float, help="List all models that fit within this VRAM budget in GB (e.g. 24, 48, 80)")
    parser.add_argument("--max-context-vram", type=float, help="Compute maximum context length (tokens) for --model within this VRAM budget in GB")
    parser.add_argument("--compare-precisions", action="store_true", help="Compare FP16/BF16, FP8/INT8, and INT4 VRAM side by side for --model")
    parser.add_argument("--bits", type=float, default=4.0, help="Bits per parameter (default: 4.0)")
    parser.add_argument("--context", type=int, default=8192, help="Context length in tokens (default: 8192)")
    parser.add_argument("--concurrency", type=int, default=1, help="Concurrent sequences (default: 1)")
    parser.add_argument("--fp8-kv", action="store_true", help="Use FP8 KV cache instead of FP16")
    parser.add_argument("--json", action="store_true", help="Output result as JSON")
    return parser


def main(argv: List[str] | None = None) -> int:
    from dataclasses import asdict

    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    models = load_models()
    by_slug = {str(m["slug"]): m for m in models}

    if args.list_models:
        for slug in sorted(by_slug):
            print(slug)
        return 0

    if args.fit_vram is not None:
        fitting = filter_models_by_vram(
            models,
            max_vram_gb=args.fit_vram,
            bits_per_param=args.bits,
            context_length=args.context,
            concurrency=args.concurrency,
            fp8_kv=args.fp8_kv,
        )
        if args.json:
            print(json.dumps([asdict(e) for e in fitting], indent=2))
            return 0
        print(
            f"Models fitting within {args.fit_vram:g} GB VRAM "
            f"({args.bits:g}-bit, ctx={args.context}, concurrency={args.concurrency}, fp8_kv={args.fp8_kv}): "
            f"{len(fitting)}/{len(models)}"
        )
        for est in fitting:
            print(f"- {est.slug:30s} {est.total_gb:6.2f} GB (weights {est.weights_gb:.2f} + KV {est.kv_cache_gb:.2f} + overhead {est.overhead_gb:.2f})")
        return 0

    if not args.model:
        parser.error("--model is required unless --list-models or --fit-vram is set")
    if args.model not in by_slug:
        parser.error(f"Unknown model slug '{args.model}'. Run with --list-models to see available slugs.")

    if args.max_context_vram is not None:
        info = max_context_for_vram(
            by_slug[args.model],
            max_vram_gb=args.max_context_vram,
            bits_per_param=args.bits,
            concurrency=args.concurrency,
            fp8_kv=args.fp8_kv,
        )
        if args.json:
            print(json.dumps(info, indent=2))
            return 0
        print(
            f"Max context for {info['model']} ({info['slug']}) within {info['max_vram_gb']:g} GB VRAM "
            f"[{info['bits_per_param']:g}-bit, concurrency={info['concurrency']}, fp8_kv={info['fp8_kv']}]:"
        )
        print(
            f"Weights: {info['weights_gb']:.2f} GB | Overhead: {info['overhead_gb']:.2f} GB | "
            f"KV Budget: {info['kv_budget_gb']:.2f} GB"
        )
        print(f"Max Context Length: {info['max_context_tokens']:,} tokens")
        print(f"Details: https://cloudgpu.app/vram/{info['slug']}{UTM}")
        return 0

    if args.compare_precisions:
        rows = compare_precisions(
            by_slug[args.model],
            context_length=args.context,
            concurrency=args.concurrency,
            fp8_kv=args.fp8_kv,
        )
        if args.json:
            print(json.dumps({"model": by_slug[args.model]["name"], "slug": args.model, "rows": rows}, indent=2))
            return 0
        print(
            f"Precision comparison for {by_slug[args.model]['name']} ({args.model}) "
            f"[ctx={args.context}, concurrency={args.concurrency}, fp8_kv={args.fp8_kv}]:"
        )
        for row in rows:
            print(
                f"- {row['precision']:32s} {row['total_gb']:6.2f} GB "
                f"(weights {row['weights_gb']:.2f} + KV {row['kv_cache_gb']:.2f} + overhead {row['overhead_gb']:.2f}) "
                f"-> {row['recommended_gpu']}"
            )
        print(f"Details: https://cloudgpu.app/vram/{args.model}{UTM}")
        return 0

    est = estimate_vram(
        by_slug[args.model],
        bits_per_param=args.bits,
        context_length=args.context,
        concurrency=args.concurrency,
        fp8_kv=args.fp8_kv,
    )
    if args.json:
        print(json.dumps(asdict(est), indent=2))
        return 0

    print(f"Model: {est.model_name} ({est.slug})")
    print(f"Weights: {est.weights_gb:.2f} GB | KV Cache: {est.kv_cache_gb:.2f} GB | Overhead: {est.overhead_gb:.2f} GB")
    print(f"Total VRAM: {est.total_gb:.2f} GB")
    if est.fits:
        top = ", ".join(f"{f['gpu']} ({f['total_vram_gb']} GB)" for f in est.fits[:4])
        print(f"Recommended GPUs: {top}")
    else:
        print("Recommended GPUs: exceeds 8x B200 (1536 GB)")
    print(f"Details: https://cloudgpu.app/vram/{est.slug}{UTM}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
