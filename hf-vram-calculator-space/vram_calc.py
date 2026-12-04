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
