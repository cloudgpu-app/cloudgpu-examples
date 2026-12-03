#!/usr/bin/env python3
"""Zero-dependency GPU VRAM pre-flight estimator for open-weight LLMs.

Maintained by the CloudGPU team.
Interactive web calculator (100 models, no signup):
  https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4

Estimates only — framework, sliding-window attention, CUDA graphs, and batch shape
change real runtime memory. Always reserve headroom before renting a GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ModelSpec:
    slug: str
    display_name: str
    params_b: float
    kv_bytes_per_token_fp16: float
    is_moe: bool = False


# Architecture parameters read from public Hugging Face configs (2026-12-03).
# MoE models count all experts because all weights sit in GPU memory.
MODELS: Dict[str, ModelSpec] = {
    "llama-3-1-8b": ModelSpec("llama-3-1-8b", "Llama 3.1 8B", 8.03, 2 * 32 * 8 * 128 * 2),
    "deepseek-r1-distill-14b": ModelSpec("deepseek-r1-distill-14b", "DeepSeek-R1-Distill-14B", 14.8, 2 * 48 * 8 * 128 * 2),
    "qwen3-32b": ModelSpec("qwen3-32b", "Qwen3-32B", 32.8, 2 * 64 * 8 * 128 * 2),
    "llama-3-3-70b": ModelSpec("llama-3-3-70b", "Llama 3.3 70B", 70.6, 2 * 80 * 8 * 128 * 2),
    "gpt-oss-120b": ModelSpec("gpt-oss-120b", "gpt-oss-120b (MoE)", 117.0, 2 * 36 * 8 * 64 * 2, is_moe=True),
    "deepseek-r1": ModelSpec("deepseek-r1", "DeepSeek-R1 671B (MoE)", 671.0, 61 * (512 + 64) * 2, is_moe=True),
}

GPU_TIERS = [
    ("RTX 3090 / RTX 4090", 24.0, "https://cloudgpu.app/rent-rtx-4090"),
    ("RTX 5090", 32.0, "https://cloudgpu.app/rent-rtx-5090"),
    ("RTX 4090 48GB / L40S", 48.0, "https://cloudgpu.app/rent-rtx-4090-48gb"),
    ("A100 80GB / H100", 80.0, "https://cloudgpu.app/rent-h100"),
    ("H200", 141.0, "https://cloudgpu.app/rent-h200"),
    ("B200", 180.0, "https://cloudgpu.app/rent-b200"),
    ("8x H100", 640.0, "https://cloudgpu.app/rent-h100"),
    ("8x H200", 1128.0, "https://cloudgpu.app/rent-h200"),
]


def estimate_vram(
    model_slug: str,
    bits: float = 4.5,
    context_len: int = 16384,
    concurrency: int = 1,
    kv_dtype: str = "fp8",
    workload: str = "inference",
    headroom_ratio: float = 1.12,
) -> Dict[str, object]:
    if model_slug not in MODELS:
        raise ValueError(f"Unknown model '{model_slug}'. Choose from: {', '.join(sorted(MODELS))}")
    if bits <= 0 or bits > 32:
        raise ValueError("bits must be between 0 and 32")
    if context_len <= 0 or concurrency <= 0:
        raise ValueError("context_len and concurrency must be positive integers")
    if kv_dtype not in ("fp16", "fp8"):
        raise ValueError("kv_dtype must be 'fp16' or 'fp8'")
    if workload not in ("inference", "qlora", "lora", "full_ft"):
        raise ValueError("workload must be one of: inference, qlora, lora, full_ft")

    spec = MODELS[model_slug]
    weights_gb = spec.params_b * bits / 8.0
    kv_scale = 0.5 if kv_dtype == "fp8" else 1.0
    kv_gb = (spec.kv_bytes_per_token_fp16 * kv_scale * context_len * concurrency) / (1024 ** 3)
    overhead_gb = 1.0 + 0.05 * weights_gb

    training_extra_gb = 0.0
    if workload == "qlora":
        training_extra_gb = 2.0 + 0.25 * weights_gb
        kv_gb *= 0.5
    elif workload == "lora":
        training_extra_gb = 2.5 + 0.35 * weights_gb
        kv_gb *= 0.5
    elif workload == "full_ft":
        # BF16 weights + grads + AdamW states (approximate baseline without offload)
        weights_gb = spec.params_b * 2.0
        overhead_gb = 1.0 + 0.05 * weights_gb
        training_extra_gb = spec.params_b * 14.0
        kv_gb *= 0.25

    total_gb = weights_gb + kv_gb + overhead_gb + training_extra_gb
    recommended_gb = total_gb * headroom_ratio
    fitting_gpus: List[Dict[str, object]] = [
        {"gpu": name, "vram_gb": vram, "url": f"{url}?utm_source=github&utm_medium=github&utm_campaign=v4"}
        for name, vram, url in GPU_TIERS
        if vram >= recommended_gb
    ]

    page_slug = model_slug if model_slug in ("llama-3-1-8b", "qwen3-32b", "llama-3-3-70b", "gpt-oss-120b", "deepseek-r1") else None
    calculator_url = (
        f"https://cloudgpu.app/vram/{page_slug}?utm_source=github&utm_medium=github&utm_campaign=v4"
        if page_slug
        else "https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4"
    )

    return {
        "model": spec.display_name,
        "model_slug": spec.slug,
        "is_moe": spec.is_moe,
        "workload": workload,
        "bits_per_param": bits if workload != "full_ft" else 16.0,
        "context_len": context_len,
        "concurrency": concurrency,
        "kv_dtype": kv_dtype,
        "weights_gb": round(weights_gb, 2),
        "kv_cache_gb": round(kv_gb, 2),
        "training_extra_gb": round(training_extra_gb, 2),
        "runtime_overhead_gb": round(overhead_gb, 2),
        "total_estimated_gb": round(total_gb, 2),
        "with_headroom_gb": round(recommended_gb, 2),
        "fitting_gpus": fitting_gpus,
        "calculator_url": calculator_url,
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-flight GPU VRAM estimator for open-weight LLMs.")
    parser.add_argument("--model", default="qwen3-32b", choices=sorted(MODELS.keys()))
    parser.add_argument("--bits", type=float, default=4.5, help="Bits per parameter (e.g. 4.5 for Q4_K_M, 8 for FP8, 16 for BF16)")
    parser.add_argument("--context", type=int, default=16384, help="Context length in tokens")
    parser.add_argument("--concurrency", type=int, default=1, help="Concurrent sequences")
    parser.add_argument("--kv", default="fp8", choices=["fp8", "fp16"], help="KV cache precision")
    parser.add_argument("--workload", default="inference", choices=["inference", "qlora", "lora", "full_ft"])
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    args = parser.parse_args(argv)

    result = estimate_vram(
        model_slug=args.model,
        bits=args.bits,
        context_len=args.context,
        concurrency=args.concurrency,
        kv_dtype=args.kv,
        workload=args.workload,
    )

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Model:       {result['model']} ({result['workload']}, {result['bits_per_param']}-bit)")
        print(f"Context:     {result['context_len']} tokens x {result['concurrency']} seq ({result['kv_dtype']} KV)")
        print(f"Breakdown:   weights={result['weights_gb']} GB | kv={result['kv_cache_gb']} GB | "
              f"train={result['training_extra_gb']} GB | overhead={result['runtime_overhead_gb']} GB")
        print(f"Total est.:  {result['total_estimated_gb']} GB (with headroom: {result['with_headroom_gb']} GB)")
        fits = [f"{g['gpu']} ({int(g['vram_gb'])} GB)" for g in result["fitting_gpus"]]
        print(f"Fits on:     {', '.join(fits) if fits else 'Multi-node required'}")
        print(f"Web calc:    {result['calculator_url']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
