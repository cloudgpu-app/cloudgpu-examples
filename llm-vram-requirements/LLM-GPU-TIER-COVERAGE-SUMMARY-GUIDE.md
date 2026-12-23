# Single-GPU VRAM Tier Coverage Summary: 24 GB to 192 GB (100 Open-Weight LLMs, 2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Context Growth Summary (8K→128K)](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.md) | [Concurrency Overhead Summary (1→4)](./LLM-CONCURRENCY-OVERHEAD-SUMMARY-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). How many open-weight LLMs fit on a single **24 GB, 32 GB, 48 GB, 80 GB, 141 GB, or 192 GB GPU**, and what is the largest parameter count each GPU tier can run? From our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`), we generated a 9-row derived coverage summary table ([`open_llm_vram_gpu_tier_coverage_summary.csv`](./open_llm_vram_gpu_tier_coverage_summary.csv) / [`.jsonl`](./open_llm_vram_gpu_tier_coverage_summary.jsonl)) across **8K, 32K, and 128K** context lengths × **FP16, FP8, and INT4** (`concurrency=1`, FP16 KV cache, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. Single-GPU Model Coverage Across 6 VRAM Tiers (100 Models, Concurrency = 1)

| Context | Precision | 24 GB ([4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[3090](https://cloudgpu.app/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 32 GB ([5090](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 48 GB ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[4090 48GB](https://cloudgpu.app/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 80 GB ([A100](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 141 GB ([H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 192 GB ([B200](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
|---|---|---:|---:|---:|---:|---:|---:|
| **8K** | **FP16** | 38 (max 10.3B) | 42 (max 14.0B) | 54 (max 21.0B) | 75 (max 34.8B) | 77 (max 46.7B) | 85 (max 78.0B) |
| **8K** | **FP8** | 54 (max 21.0B) | 59 (max 24.0B) | 76 (max 41.9B) | 83 (max 72.7B) | 89 (max 123.0B) | 90 (max 141.0B) |
| **8K** | **INT4** | **76** (max 41.9B) | **77** (max 46.7B) | **85** (max 78.0B) | **90** (max 141.0B) | **91** (max 235.0B) | **92** (max 355.0B) |
| **32K** | **FP16** | 35 (max 9.4B) | 38 (max 12.2B) | 52 (max 21.0B) | 73 (max 33.7B) | 77 (max 46.7B) | 85 (max 78.0B) |
| **32K** | **FP8** | 49 (max 15.9B) | 58 (max 24.0B) | 75 (max 34.8B) | 77 (max 46.7B) | 88 (max 116.8B) | 90 (max 141.0B) |
| **32K** | **INT4** | **61** (max 32.0B) | **76** (max 46.7B) | **77** (max 46.7B) | **89** (max 123.0B) | **91** (max 235.0B) | **91** (max 235.0B) |
| **128K** | **FP16** | 17 (max 8.0B) | 26 (max 9.4B) | 40 (max 15.9B) | 60 (max 32.0B) | 77 (max 46.7B) | 82 (max 70.6B) |
| **128K** | **FP8** | 27 (max 15.7B) | 39 (max 21.0B) | 56 (max 32.0B) | 75 (max 46.7B) | 88 (max 116.8B) | 90 (max 141.0B) |
| **128K** | **INT4** | **36** (max 21.0B) | **45** (max 32.0B) | **61** (max 46.7B) | **85** (max 116.8B) | **90** (max 141.0B) | **91** (max 235.0B) |

---

## 2. Direct Answers to Single-GPU Sizing Questions

### How many open-weight LLMs fit on a 24 GB vs 32 GB vs 48 GB GPU?
**Direct answer:** At **32K context in INT4** (`concurrency=1`), a **24 GB GPU** ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) fits **61 / 100** models (up to `32.0B`), stepping up to **32 GB** ([RTX 5090](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) unlocks **76 / 100** models (up to `46.7B`), and a **48 GB GPU** ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) covers **77 / 100** at 32K and **85 / 100** at 8K (up to `78.0B` including 70B-class models in INT4).

### When do you need an 80 GB, 141 GB, or 192 GB datacenter GPU?
**Direct answer:** A single **80 GB GPU** ([A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) covers **90 / 100** models at 8K INT4 and **85 / 100** even at **128K INT4** (up to `116.8B`). Moving to **141 GB** ([H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) or **192 GB** ([B200](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) enables single-GPU serving of `235B`–`355B` MoE models in INT4 and `70B+` models in **FP16** (up to `78.0B` at 8K/32K and `70.6B` at 128K on B200).

---

## 3. Related CloudGPU Resources

- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU Rental for LLM Inference & vLLM:** [LLM Inference](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [vLLM Hosting](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
