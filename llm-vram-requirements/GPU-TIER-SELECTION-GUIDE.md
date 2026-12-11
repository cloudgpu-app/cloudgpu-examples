# Single-GPU Tier Selection Guide: 24 GB vs 32 GB vs 48 GB vs 80 GB vs 141 GB vs 192 GB (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [RTX 4090 vs 5090 vs A100 Comparison](https://cloudgpu.app/compare/rtx-4090-vs-5090-vs-a100?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Max Context by GPU](./MAX-CONTEXT-BY-GPU.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). Choosing the right single-GPU VRAM tier determines which open-weight LLMs fit without multi-GPU tensor parallelism and how much context headroom remains for KV cache.

All counts and VRAM figures below come directly from our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`), calculated with the exact formulas used by the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`Total VRAM = Weights + KV Cache + 1 GB + 5% Weights`).

---

## 1. How Many of the 100 Open-Weight LLMs Fit on Each Single-GPU Tier?

Counts below are for **concurrency = 1** with **FP16 KV cache** across **8K** and **32K** context lengths:

| Single-GPU Tier | Representative GPUs | 8K INT4 | 8K INT8/FP8 | 8K FP16 | 32K INT4 | 32K INT8/FP8 | 32K FP16 | CloudGPU Rental Pages |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **24 GB** | RTX 4090 / RTX 3090 | **76 / 100** | 54 / 100 | 38 / 100 | **61 / 100** | 49 / 100 | 35 / 100 | [RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 3090](https://cloudgpu.app/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **32 GB** | RTX 5090 | **77 / 100** | 59 / 100 | 42 / 100 | **76 / 100** | 58 / 100 | 38 / 100 | [RTX 5090](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **48 GB** | L40S / RTX 4090 48GB | **85 / 100** | 76 / 100 | 54 / 100 | **77 / 100** | 75 / 100 | 52 / 100 | [L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 4090 48GB](https://cloudgpu.app/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **80 GB** | A100 80GB / H100 | **90 / 100** | 83 / 100 | 75 / 100 | **89 / 100** | 77 / 100 | 73 / 100 | [A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **141 GB** | H200 | **91 / 100** | 89 / 100 | 77 / 100 | **91 / 100** | 88 / 100 | 77 / 100 | [H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **192 GB** | B200 | **92 / 100** | 90 / 100 | 85 / 100 | **91 / 100** | 90 / 100 | 85 / 100 | [B200](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. Popular Model Placement by Precision (32K Context, Concurrency = 1)

| Model | INT4 Total VRAM | Min Single GPU (INT4) | INT8 / FP8 Total VRAM | Min Single GPU (INT8/FP8) | FP16 / BF16 Total VRAM | Min Single GPU (FP16) | Dedicated VRAM Page |
|---|---:|---|---:|---|---:|---|---|
| **Llama 3.1 8B Instruct** | 9.22 GB | 24 GB (RTX 4090) | 13.43 GB | 24 GB (RTX 4090) | 21.86 GB | 24 GB (RTX 4090) | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Mistral Small 3.1 24B** | 18.60 GB | 24 GB (RTX 4090) | 31.20 GB | 32 GB (RTX 5090) | 56.40 GB | 80 GB (A100 / H100) | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Qwen3-30B-A3B (MoE)** | 20.01 GB | 24 GB (RTX 4090) | 36.02 GB | 48 GB (L40S) | 68.05 GB | 80 GB (A100 / H100) | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **Qwen3-32B** | 26.22 GB | 32 GB (RTX 5090) | 43.44 GB | 48 GB (L40S) | 77.88 GB | 80 GB (A100 / H100) | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Gemma 3 27B IT** | 30.88 GB | 32 GB (RTX 5090) | 45.27 GB | 48 GB (L40S) | 74.04 GB | 80 GB (A100 / H100) | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Llama 3.3 70B Instruct** | 48.06 GB | 80 GB (A100 / H100)* | 85.13 GB | 141 GB (H200) | 159.26 GB | 192 GB (B200) | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen2.5-72B-Instruct** | 49.17 GB | 80 GB (A100 / H100)* | 87.34 GB | 141 GB (H200) | 163.67 GB | 192 GB (B200) | [/vram/qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b) |
| **GPT-OSS-120B (MoE)** | 64.57 GB | 80 GB (A100 / H100) | 125.89 GB | 141 GB (H200) | 248.53 GB | Multi-GPU | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **Qwen3-235B-A22B (MoE)** | 130.25 GB | 141 GB (H200) | 253.62 GB | Multi-GPU | 500.38 GB | Multi-GPU | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |

*\*At 8K context (INT4, concurrency = 1), Llama 3.3 70B (40.56 GB) and Qwen2.5-72B (41.67 GB) both fit on a single 48 GB GPU such as L40S or RTX 4090 48GB.*

---

## 3. Direct Answers to Common GPU Selection Questions

### What does upgrading from 24 GB (RTX 4090) to 32 GB (RTX 5090) actually unlock?
**Direct answer:** At **8K context (INT4)**, 24 GB and 32 GB look similar (76 vs 77 of 100 models). At **32K context (INT4)**, however, **32 GB unlocks 15 additional models** (**76 / 100** vs **61 / 100**), including **Qwen3-32B** (26.22 GB) and **Gemma 3 27B IT** (30.88 GB) on a single GPU without shrinking context or enabling FP8 KV cache. It also unlocks **Mistral Small 3.1 24B in FP8/INT8** (31.20 GB at 32K).

### When should I choose 48 GB (L40S / RTX 4090 48GB) vs 80 GB (A100 / H100)?
**Direct answer:**
- Choose **48 GB** when running **24B–32B models in FP8/INT8 at 32K** (75 / 100 models fit, including Qwen3-32B at 43.44 GB and Gemma 3 27B IT at 45.27 GB) or **70B–72B models in INT4 at 8K** (Llama 3.3 70B = 40.56 GB).
- Choose **80 GB** when running **70B–72B models in INT4 at 32K+** (Llama 3.3 70B = 48.06 GB, leaving ~32 GB for concurrent KV cache), **120B MoE models in INT4** (GPT-OSS-120B = 64.57 GB), or **24B–32B models in full FP16/BF16** (73 / 100 models fit at 32K).

### Which single GPU can run 70B models in FP8/FP16 or 235B MoE models without multi-GPU?
**Direct answer:**
- **141 GB ([H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** Runs **Llama 3.3 70B** (85.13 GB), **Qwen2.5-72B** (87.34 GB), and **GPT-OSS-120B** (125.89 GB) in **FP8/INT8 at 32K**, plus **Qwen3-235B-A22B** in **INT4 at 32K** (130.25 GB) on a single card.
- **192 GB ([B200](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** Runs **Llama 3.3 70B** (159.26 GB) and **Qwen2.5-72B** (163.67 GB) in full **FP16/BF16 at 32K**, and **GLM-4.5 355B MoE** in **INT4 at 8K** (190.25 GB) on a single card.

---

## 4. Related CloudGPU Resources

- **Interactive VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU Comparison Page:** [RTX 4090 vs RTX 5090 vs A100](https://cloudgpu.app/compare/rtx-4090-vs-5090-vs-a100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
