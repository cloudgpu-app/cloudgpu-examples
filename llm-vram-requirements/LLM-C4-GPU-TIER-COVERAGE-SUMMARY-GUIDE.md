# Concurrency=4 Single-GPU VRAM Tier Coverage Summary: FP16 KV vs FP8 KV (100 Open-Weight LLMs, 2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Single-GPU Tier Coverage (c=1)](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.md) | [Concurrency Overhead Summary (1→4)](./LLM-CONCURRENCY-OVERHEAD-SUMMARY-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). How many open-weight LLMs can serve **4 concurrent users (`concurrency=4`)** on a single **24 GB, 32 GB, 48 GB, 80 GB, 141 GB, or 192 GB GPU** at **32K and 128K** context, and how many additional models does **FP8 KV cache** unlock? From our **1,200-row concurrency dataset** (`open_llm_vram_concurrency_fp8kv.csv`), we generated a 12-row derived coverage summary table ([`open_llm_vram_c4_gpu_tier_coverage_summary.csv`](./open_llm_vram_c4_gpu_tier_coverage_summary.csv) / [`.jsonl`](./open_llm_vram_c4_gpu_tier_coverage_summary.jsonl)) across **32K and 128K** × **FP16, FP8, and INT4** weights × **FP16 vs FP8 KV cache** (`Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. Concurrency=4 Single-GPU Model Coverage (100 Models, FP16 KV vs FP8 KV)

| Context | Weights | KV Cache | 24 GB ([4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[3090](https://cloudgpu.app/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 32 GB ([5090](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 48 GB ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[4090 48GB](https://cloudgpu.app/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 80 GB ([A100](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 141 GB ([H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 192 GB ([B200](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **32K** | FP16 | FP16 | 17 | 26 | 40 | 60 | 77 | 82 |
| **32K** | FP16 | **FP8** | 25 | 34 | 49 | 62 | 77 | 85 |
| **32K** | FP8 | FP16 | 27 | 39 | 56 | 75 | 88 | 90 |
| **32K** | FP8 | **FP8** | 39 | 50 | 61 | 77 | 88 | 90 |
| **32K** | INT4 | FP16 | 36 | 45 | 61 | 85 | 90 | 91 |
| **32K** | INT4 | **FP8** | **56** | **62** | **76** | **88** | **91** | **91** |
| **128K** | FP16 | FP16 | 5 | 6 | 16 | 28 | 56 | 61 |
| **128K** | FP16 | **FP8** | 6 | 15 | 27 | 43 | 73 | 76 |
| **128K** | FP8 | FP16 | 6 | 8 | 19 | 36 | 60 | 72 |
| **128K** | FP8 | **FP8** | 16 | 21 | 36 | 57 | 75 | 87 |
| **128K** | INT4 | FP16 | 7 | 11 | 19 | 39 | 63 | 75 |
| **128K** | INT4 | **FP8** | **18** | **25** | **43** | **62** | **88** | **90** |

---

## 2. Direct Answers to Concurrency=4 Single-GPU Sizing Questions

### How many models can a 24 GB or 48 GB GPU serve at concurrency=4?
**Direct answer:** At **32K context in INT4**, enabling **FP8 KV cache** (`--kv-cache-dtype fp8` in vLLM / SGLang) lifts a single **24 GB GPU** ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) from **36 → 56 / 100 models** (`+20 models`) and a single **48 GB GPU** ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) from **61 → 76 / 100 models** (`+15 models`). At **128K context in INT4**, FP8 KV cache more than doubles 48 GB single-GPU coverage from **19 → 43 / 100 models**.

### Which single GPU handles 4 concurrent 128K sessions across most open-weight LLMs?
**Direct answer:** With **INT4 weights + FP8 KV cache** at **128K context (`concurrency=4`)**, a single **80 GB GPU** ([A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) fits **62 / 100 models** (vs **39** with FP16 KV), a single **141 GB [H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** fits **88 / 100 models** (vs **63** with FP16 KV), and a single **192 GB [B200](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** reaches **90 / 100 models**.

---

## 3. Related CloudGPU Resources

- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU Rental for LLM Inference & vLLM:** [LLM Inference](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [vLLM Hosting](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
