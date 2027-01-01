#!/usr/bin/env python3
"""Generate the CloudGPU Open-Weight LLM VRAM Requirements Dataset.

Reuses the exact calculation functions from ../hf-vram-calculator-space/vram_calc.py
so every number matches https://cloudgpu.app/gpu-vram-calculator and the Hugging Face Space.
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPACE_DIR = ROOT.parent / "hf-vram-calculator-space"
sys.path.insert(0, str(SPACE_DIR))

from vram_calc import estimate_vram, load_models, per_token_kv_bytes  # noqa: E402

def context_metadata(slug, tokens):
    limits = {
        "hermes-3-llama-3-1-70b": ("NousResearch/Hermes-3-Llama-3.1-70B", 131072, "2027-01-02"),
        "hermes-3-llama-3-1-8b": ("NousResearch/Hermes-3-Llama-3.1-8B", 131072, "2027-01-02"),
        "devstral-small-24b": ("mistralai/Devstral-Small-2505", 131072, "2027-01-02"),
        "glm-4-32b": ("zai-org/GLM-4-32B-0414", 32768, "2027-01-02"),
        "mistral-nemo-12b": ("mistralai/Mistral-Nemo-Instruct-2407", 131072, "2027-01-01"),
        "gpt-oss-20b": ("openai/gpt-oss-20b", 131072, "2027-01-01"),
        "gpt-oss-120b": ("openai/gpt-oss-120b", 131072, "2027-01-01"),
        "deepseek-r1-distill-qwen-14b": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", 131072, "2027-01-01"),
        "deepseek-r1-distill-qwen-7b": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", 131072, "2027-01-01"),
        "deepseek-r1-distill-llama-8b": ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", 131072, "2027-01-01"),
        "glm-4-5": ("zai-org/GLM-4.5", 131072, "2027-01-01"),
        "phi-4-14b": ("microsoft/phi-4", 16384, "2027-01-01"),
        "glm-4-5-air": ("zai-org/GLM-4.5-Air", 131072, "2027-01-01"),
        "deepseek-r1-distill-qwen-32b": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-32B", 131072, "2027-01-01"),
        "deepseek-r1-distill-llama-70b": ("deepseek-ai/DeepSeek-R1-Distill-Llama-70B", 131072, "2027-01-01"),
        "mistral-small-3-1-24b": ("mistralai/Mistral-Small-3.1-24B-Instruct-2503", 131072, "2027-01-01"),
        "deepseek-r1": ("deepseek-ai/DeepSeek-R1", 163840, "2027-01-01"),
        "deepseek-v3-1": ("deepseek-ai/DeepSeek-V3.1", 163840, "2027-01-01"),
        "qwen3-coder-30b-a3b": ("Qwen/Qwen3-Coder-30B-A3B-Instruct", 262144, "2027-01-01"),
        "qwen3-coder-480b-a35b": ("Qwen/Qwen3-Coder-480B-A35B-Instruct", 262144, "2027-01-01"),
        "qwen2-5-0-5b": ("Qwen/Qwen2.5-0.5B-Instruct", 32768, "2026-12-31"),
        "qwen2-5-1-5b": ("Qwen/Qwen2.5-1.5B-Instruct", 32768, "2026-12-31"),
        "qwen2-5-3b": ("Qwen/Qwen2.5-3B-Instruct", 32768, "2026-12-31"),
        "qwen2-5-7b": ("Qwen/Qwen2.5-7B-Instruct", 32768, "2026-12-31"),
        "qwen2-5-32b": ("Qwen/Qwen2.5-32B-Instruct", 32768, "2026-12-31"),
        "qwen2-5-14b": ("Qwen/Qwen2.5-14B-Instruct", 32768, "2026-12-31"),
        "qwen2-5-72b": ("Qwen/Qwen2.5-72B-Instruct", 32768, "2026-12-31"),
        "qwen2-5-vl-7b": ("Qwen/Qwen2.5-VL-7B-Instruct", 128000, "2026-12-31"),
        "qwen2-5-vl-32b": ("Qwen/Qwen2.5-VL-32B-Instruct", 128000, "2026-12-31"),
        "qwen2-5-vl-72b": ("Qwen/Qwen2.5-VL-72B-Instruct", 128000, "2026-12-31"),
        "qwen2-5-coder-7b": ("Qwen/Qwen2.5-Coder-7B-Instruct", 32768, "2026-12-31"),
        "qwen2-5-coder-14b": ("Qwen/Qwen2.5-Coder-14B-Instruct", 32768, "2026-12-31"),
        "qwen2-5-coder-32b": ("Qwen/Qwen2.5-Coder-32B-Instruct", 32768, "2026-12-31"),
        "qwen3-0-6b": ("Qwen/Qwen3-0.6B", 40960, "2026-12-31"),
        "qwen3-1-7b": ("Qwen/Qwen3-1.7B", 40960, "2026-12-31"),
        "qwen3-8b": ("Qwen/Qwen3-8B", 40960, "2026-12-31"),
        "qwen3-14b": ("Qwen/Qwen3-14B", 40960, "2026-12-31"),
        "qwen3-32b": ("Qwen/Qwen3-32B", 40960, "2026-12-31"),
        "qwen3-30b-a3b": ("Qwen/Qwen3-30B-A3B", 40960, "2026-12-31"),
        "qwen3-235b-a22b": ("Qwen/Qwen3-235B-A22B", 40960, "2026-12-31"),
        "qwen3-4b": ("Qwen/Qwen3-4B", 40960, "2026-12-31"),
    }
    if slug not in limits:
        return {"context_status": "unchecked", "config_checked_at": "", "config_url": ""}
    repo, limit, checked_at = limits[slug]
    return {
        "context_status": "above_config_limit" if tokens > limit else "within_config_limit",
        "config_checked_at": checked_at,
        "config_url": f"https://huggingface.co/{repo}/raw/main/config.json",
    }


PRECISIONS = [
    ("FP16 / BF16 (16-bit)", 16.0),
    ("FP8 / INT8 (8-bit)", 8.0),
    ("INT4 / AWQ / GPTQ / Q4 (4-bit)", 4.0),
]

CONTEXT_LENGTHS = [8192, 32768, 131072]
CONCURRENCY_CONTEXT_LENGTHS = [32768, 131072]

FIELDNAMES = [
    "slug",
    "model_name",
    "hf_repo",
    "params_b",
    "kv_type",
    "precision",
    "bits_per_param",
    "context_length",
    "concurrency",
    "weights_gb",
    "kv_cache_gb",
    "overhead_gb",
    "total_vram_gb",
    "recommended_gpu",
    "recommended_gpu_vram_gb",
    "headroom_gb",
    "rent_gpu_url",
    "vram_page_url",
    "calculator_url",
    "pricing_url",
    "updated_at",
    "context_status",
    "config_checked_at",
    "config_url",
]

CONCURRENCY_FIELDNAMES = [
    "slug",
    "model_name",
    "hf_repo",
    "params_b",
    "kv_type",
    "precision",
    "bits_per_param",
    "context_length",
    "concurrency",
    "kv_cache_precision",
    "weights_gb",
    "kv_cache_gb",
    "overhead_gb",
    "total_vram_gb",
    "recommended_gpu",
    "recommended_gpu_vram_gb",
    "headroom_gb",
    "rent_gpu_url",
    "vram_page_url",
    "calculator_url",
    "pricing_url",
    "updated_at",
]

ARCH_INDEX_FIELDNAMES = [
    "slug",
    "model_name",
    "hf_repo",
    "hf_config_url",
    "params_b",
    "num_hidden_layers",
    "kv_type",
    "num_key_value_heads",
    "head_dim",
    "kv_lora_rank",
    "qk_rope_head_dim",
    "default_context",
    "vram_page_url",
    "calculator_url",
    "updated_at",
]

MULTI_GPU_FIELDNAMES = [
    "slug",
    "model_name",
    "hf_repo",
    "params_b",
    "precision",
    "bits_per_param",
    "context_length",
    "concurrency",
    "total_vram_gb",
    "rtx_4090_24gb_count",
    "rtx_5090_32gb_count",
    "l40s_48gb_count",
    "h100_80gb_count",
    "h200_141gb_count",
    "b200_192gb_count",
    "min_single_gpu_option",
    "vram_page_url",
    "calculator_url",
    "updated_at",
]

MAX_CONTEXT_FIELDNAMES = [
    "slug",
    "model_name",
    "hf_repo",
    "params_b",
    "kv_type",
    "precision",
    "bits_per_param",
    "weights_gb",
    "overhead_gb",
    "base_vram_gb",
    "kv_bytes_per_token_fp16",
    "kv_bytes_per_token_fp8",
    "max_tokens_24gb_fp16kv",
    "max_tokens_32gb_fp16kv",
    "max_tokens_48gb_fp16kv",
    "max_tokens_80gb_fp16kv",
    "max_tokens_141gb_fp16kv",
    "max_tokens_192gb_fp16kv",
    "max_tokens_24gb_fp8kv",
    "max_tokens_32gb_fp8kv",
    "max_tokens_48gb_fp8kv",
    "max_tokens_80gb_fp8kv",
    "max_tokens_141gb_fp8kv",
    "max_tokens_192gb_fp8kv",
    "vram_page_url",
    "calculator_url",
    "updated_at",
]


def build_rows(updated_at: str) -> list[dict[str, object]]:
    models = load_models(SPACE_DIR / "models.json")
    rows: list[dict[str, object]] = []
    for model in models:
        for precision_label, bits in PRECISIONS:
            for ctx in CONTEXT_LENGTHS:
                est = estimate_vram(
                    model=model,
                    bits_per_param=bits,
                    context_length=ctx,
                    concurrency=1,
                    fp8_kv=False,
                )
                best_fit = est.fits[0] if est.fits else None
                rent_url = (
                    str(best_fit["url"]).split("?")[0]
                    if best_fit
                    else "https://cloudgpu.app/rent-gpu"
                )
                rows.append(
                    {
                        "slug": model["slug"],
                        "model_name": model["name"],
                        "hf_repo": model["hf_repo"],
                        "params_b": model["params_b"],
                        "kv_type": model.get("kv_type", "gqa"),
                        "precision": precision_label,
                        "bits_per_param": bits,
                        "context_length": ctx,
                        "concurrency": 1,
                        "weights_gb": est.weights_gb,
                        "kv_cache_gb": est.kv_cache_gb,
                        "overhead_gb": est.overhead_gb,
                        "total_vram_gb": est.total_gb,
                        "recommended_gpu": best_fit["gpu"] if best_fit else "Multi-node",
                        "recommended_gpu_vram_gb": (
                            best_fit["total_vram_gb"] if best_fit else None
                        ),
                        "headroom_gb": best_fit["headroom_gb"] if best_fit else None,
                        "rent_gpu_url": rent_url,
                        "vram_page_url": f"https://cloudgpu.app/vram/{model['slug']}",
                        "calculator_url": "https://cloudgpu.app/gpu-vram-calculator",
                        "pricing_url": "https://cloudgpu.app/pricing",
                        "updated_at": updated_at,
                        **context_metadata(model["slug"], ctx),
                    }
                )
    return rows


def build_concurrency_rows(updated_at: str) -> list[dict[str, object]]:
    models = load_models(SPACE_DIR / "models.json")
    rows: list[dict[str, object]] = []
    for model in models:
        for precision_label, bits in PRECISIONS:
            for ctx in CONCURRENCY_CONTEXT_LENGTHS:
                for fp8_kv, kv_label in [(False, "FP16"), (True, "FP8")]:
                    est = estimate_vram(
                        model=model,
                        bits_per_param=bits,
                        context_length=ctx,
                        concurrency=4,
                        fp8_kv=fp8_kv,
                    )
                    best_fit = est.fits[0] if est.fits else None
                    rent_url = (
                        str(best_fit["url"]).split("?")[0]
                        if best_fit
                        else "https://cloudgpu.app/rent-gpu"
                    )
                    rows.append(
                        {
                            "slug": model["slug"],
                            "model_name": model["name"],
                            "hf_repo": model["hf_repo"],
                            "params_b": model["params_b"],
                            "kv_type": model.get("kv_type", "gqa"),
                            "precision": precision_label,
                            "bits_per_param": bits,
                            "context_length": ctx,
                            "concurrency": 4,
                            "kv_cache_precision": kv_label,
                            "weights_gb": est.weights_gb,
                            "kv_cache_gb": est.kv_cache_gb,
                            "overhead_gb": est.overhead_gb,
                            "total_vram_gb": est.total_gb,
                            "recommended_gpu": best_fit["gpu"] if best_fit else "Multi-node",
                            "recommended_gpu_vram_gb": (
                                best_fit["total_vram_gb"] if best_fit else None
                            ),
                            "headroom_gb": best_fit["headroom_gb"] if best_fit else None,
                            "rent_gpu_url": rent_url,
                            "vram_page_url": f"https://cloudgpu.app/vram/{model['slug']}",
                            "calculator_url": "https://cloudgpu.app/gpu-vram-calculator",
                            "pricing_url": "https://cloudgpu.app/pricing",
                            "updated_at": updated_at,
                        }
                    )
    return rows


def write_pair(rows: list[dict[str, object]], fieldnames: list[str], stem: str) -> None:
    csv_path = ROOT / f"{stem}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    jsonl_path = ROOT / f"{stem}.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} rows to {csv_path.name} and {jsonl_path.name}")


def build_architecture_index(updated_at: str) -> list[dict[str, object]]:
    models = load_models(SPACE_DIR / "models.json")
    rows: list[dict[str, object]] = []
    for model in models:
        hf_repo = model["hf_repo"]
        rows.append(
            {
                "slug": model["slug"],
                "model_name": model["name"],
                "hf_repo": hf_repo,
                "hf_config_url": f"https://huggingface.co/{hf_repo}/blob/main/config.json",
                "params_b": model["params_b"],
                "num_hidden_layers": model.get("num_hidden_layers"),
                "kv_type": model.get("kv_type", "gqa"),
                "num_key_value_heads": model.get("num_key_value_heads"),
                "head_dim": model.get("head_dim"),
                "kv_lora_rank": model.get("kv_lora_rank"),
                "qk_rope_head_dim": model.get("qk_rope_head_dim"),
                "default_context": model.get("default_context"),
                "vram_page_url": f"https://cloudgpu.app/vram/{model['slug']}",
                "calculator_url": "https://cloudgpu.app/gpu-vram-calculator",
                "updated_at": updated_at,
            }
        )
    return rows


def _min_gpu_count(total_vram_gb: float, per_gpu_vram_gb: int) -> str:
    for count in (1, 2, 4, 8):
        if per_gpu_vram_gb * count >= total_vram_gb:
            return str(count)
    return ">8"


def build_multi_gpu_rows(updated_at: str) -> list[dict[str, object]]:
    models = load_models(SPACE_DIR / "models.json")
    rows: list[dict[str, object]] = []
    for model in models:
        for precision_label, bits in PRECISIONS:
            est = estimate_vram(
                model=model,
                bits_per_param=bits,
                context_length=32768,
                concurrency=1,
                fp8_kv=False,
            )
            single_gpu_fits = [
                f["gpu"] for f in est.fits if not str(f["gpu"]).startswith(("2x ", "4x ", "8x "))
            ]
            rows.append(
                {
                    "slug": model["slug"],
                    "model_name": model["name"],
                    "hf_repo": model["hf_repo"],
                    "params_b": model["params_b"],
                    "precision": precision_label,
                    "bits_per_param": bits,
                    "context_length": 32768,
                    "concurrency": 1,
                    "total_vram_gb": est.total_gb,
                    "rtx_4090_24gb_count": _min_gpu_count(est.total_gb, 24),
                    "rtx_5090_32gb_count": _min_gpu_count(est.total_gb, 32),
                    "l40s_48gb_count": _min_gpu_count(est.total_gb, 48),
                    "h100_80gb_count": _min_gpu_count(est.total_gb, 80),
                    "h200_141gb_count": _min_gpu_count(est.total_gb, 141),
                    "b200_192gb_count": _min_gpu_count(est.total_gb, 192),
                    "min_single_gpu_option": (
                        single_gpu_fits[0] if single_gpu_fits else "Multi-GPU required"
                    ),
                    "vram_page_url": f"https://cloudgpu.app/vram/{model['slug']}",
                    "calculator_url": "https://cloudgpu.app/gpu-vram-calculator",
                    "updated_at": updated_at,
                }
            )
    return rows


def _max_kv_tokens(gpu_vram_gb: int, base_vram_gb: float, bytes_per_token: float) -> int:
    remaining_gb = gpu_vram_gb - base_vram_gb
    if remaining_gb <= 0 or bytes_per_token <= 0:
        return 0
    return int((remaining_gb * (1024.0 ** 3)) // bytes_per_token)


def build_max_context_rows(updated_at: str) -> list[dict[str, object]]:
    models = load_models(SPACE_DIR / "models.json")
    rows: list[dict[str, object]] = []
    for model in models:
        kv_fp16 = per_token_kv_bytes(model, fp8_kv=False)
        kv_fp8 = per_token_kv_bytes(model, fp8_kv=True)
        for precision_label, bits in PRECISIONS:
            est = estimate_vram(
                model=model,
                bits_per_param=bits,
                context_length=1,
                concurrency=1,
                fp8_kv=False,
            )
            base_vram = round(est.weights_gb + est.overhead_gb, 2)
            rows.append(
                {
                    "slug": model["slug"],
                    "model_name": model["name"],
                    "hf_repo": model["hf_repo"],
                    "params_b": model["params_b"],
                    "kv_type": model.get("kv_type", "gqa"),
                    "precision": precision_label,
                    "bits_per_param": bits,
                    "weights_gb": est.weights_gb,
                    "overhead_gb": est.overhead_gb,
                    "base_vram_gb": base_vram,
                    "kv_bytes_per_token_fp16": int(kv_fp16),
                    "kv_bytes_per_token_fp8": int(kv_fp8),
                    "max_tokens_24gb_fp16kv": _max_kv_tokens(24, base_vram, kv_fp16),
                    "max_tokens_32gb_fp16kv": _max_kv_tokens(32, base_vram, kv_fp16),
                    "max_tokens_48gb_fp16kv": _max_kv_tokens(48, base_vram, kv_fp16),
                    "max_tokens_80gb_fp16kv": _max_kv_tokens(80, base_vram, kv_fp16),
                    "max_tokens_141gb_fp16kv": _max_kv_tokens(141, base_vram, kv_fp16),
                    "max_tokens_192gb_fp16kv": _max_kv_tokens(192, base_vram, kv_fp16),
                    "max_tokens_24gb_fp8kv": _max_kv_tokens(24, base_vram, kv_fp8),
                    "max_tokens_32gb_fp8kv": _max_kv_tokens(32, base_vram, kv_fp8),
                    "max_tokens_48gb_fp8kv": _max_kv_tokens(48, base_vram, kv_fp8),
                    "max_tokens_80gb_fp8kv": _max_kv_tokens(80, base_vram, kv_fp8),
                    "max_tokens_141gb_fp8kv": _max_kv_tokens(141, base_vram, kv_fp8),
                    "max_tokens_192gb_fp8kv": _max_kv_tokens(192, base_vram, kv_fp8),
                    "vram_page_url": f"https://cloudgpu.app/vram/{model['slug']}",
                    "calculator_url": "https://cloudgpu.app/gpu-vram-calculator",
                    "updated_at": updated_at,
                }
            )
    return rows


def main() -> None:
    updated_at = date.today().isoformat()
    rows = build_rows(updated_at)
    write_pair(rows, FIELDNAMES, "open_llm_vram_dataset")

    conc_rows = build_concurrency_rows(updated_at)
    write_pair(conc_rows, CONCURRENCY_FIELDNAMES, "open_llm_vram_concurrency_fp8kv")

    arch_rows = build_architecture_index(updated_at)
    write_pair(arch_rows, ARCH_INDEX_FIELDNAMES, "model_architecture_index")

    multi_gpu_rows = build_multi_gpu_rows(updated_at)
    write_pair(multi_gpu_rows, MULTI_GPU_FIELDNAMES, "open_llm_vram_multi_gpu")

    max_ctx_rows = build_max_context_rows(updated_at)
    write_pair(max_ctx_rows, MAX_CONTEXT_FIELDNAMES, "open_llm_vram_max_context_by_gpu")


if __name__ == "__main__":
    main()
