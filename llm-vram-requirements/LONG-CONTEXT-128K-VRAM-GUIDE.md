# 128K Long-Context LLM VRAM Guide: 8K vs 128K Memory Jump & Single-GPU Fit (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache & FP8 KV Guide](./KV-CACHE-VRAM-GUIDE.md) | [Max Context by GPU](./MAX-CONTEXT-BY-GPU.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). Moving from **8K** to **128K context** (16× more tokens) dramatically changes GPU sizing. On a 24 GB GPU, **76 / 100** open-weight models fit at 8K INT4—but only **36 / 100** fit at 128K INT4 with FP16 KV cache.

All counts and VRAM figures below come directly from our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`), calculated with the exact formulas used by the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`Total VRAM = Weights + KV Cache + 1 GB + 5% Weights`).

---

## 1. How Many of the 100 Models Fit at 128K Context? (Concurrency = 1, FP16 KV)

| Single-GPU Tier | Representative GPUs | 128K INT4 | 128K INT8 / FP8 | 128K FP16 / BF16 | CloudGPU Rental Pages |
|---|---|---:|---:|---:|---|
| **24 GB** | RTX 4090 / RTX 3090 | **36 / 100** | 27 / 100 | 17 / 100 | [RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 3090](https://cloudgpu.app/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **32 GB** | RTX 5090 | **45 / 100** | 39 / 100 | 26 / 100 | [RTX 5090](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **48 GB** | L40S / RTX 4090 48GB | **61 / 100** | 56 / 100 | 40 / 100 | [L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **80 GB** | A100 80GB / H100 | **85 / 100** | 75 / 100 | 60 / 100 | [A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **141 GB** | H200 | **90 / 100** | 88 / 100 | 77 / 100 | [H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **192 GB** | B200 | **91 / 100** | 90 / 100 | 82 / 100 | [B200](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. 8K → 128K VRAM Jump for 11 Flagship Models (INT4 Weights, Concurrency = 1, FP16 KV)

| Model | 8K Total VRAM | 128K Total VRAM | 8K → 128K Jump | Min Single GPU at 128K (INT4) | Dedicated VRAM Page |
|---|---:|---:|---:|---|---|
| **Gemma 3 27B IT** | 19.26 GB | **77.39 GB** | **+58.13 GB** | 80 GB (A100 / H100) | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Llama 3.3 70B Instruct** | 40.56 GB | **78.06 GB** | **+37.50 GB** | 80 GB (A100 / H100) | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen3-32B** | 20.22 GB | **50.22 GB** | **+30.00 GB** | 80 GB (A100 / H100) | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-235B-A22B (MoE)** | 125.84 GB | **147.88 GB** | **+22.04 GB** | 192 GB (B200) | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Mistral Small 3.1 24B** | 14.85 GB | **33.60 GB** | **+18.75 GB** | 48 GB (L40S) | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Qwen3-14B** | 10.02 GB | **28.77 GB** | **+18.75 GB** | 32 GB (RTX 5090) | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Llama 3.1 8B Instruct** | 6.22 GB | **21.22 GB** | **+15.00 GB** | 24 GB (RTX 4090) | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen3-30B-A3B (MoE)** | 17.76 GB | **29.01 GB** | **+11.25 GB** | 32 GB (RTX 5090) | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **GPT-OSS-120B (MoE)** | 62.88 GB | **71.32 GB** | **+8.44 GB** | 80 GB (A100 / H100) | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **DeepSeek-R1 (671B MoE)** | 353.81 GB | **361.85 GB** | **+8.04 GB** | Multi-GPU (8× 48GB / 8× 80GB) | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Qwen 2.5 7B Instruct** | 5.43 GB | **11.99 GB** | **+6.56 GB** | 24 GB (RTX 4090) | [/vram/qwen2-5-7b](https://cloudgpu.app/vram/qwen2-5-7b) |

---

## 3. Direct Answers to Common 128K Long-Context Questions

### Can a single 80 GB GPU (A100 80GB or H100) run Llama 3.3 70B at full 128K context?
**Direct answer:** Yes, in **INT4** at **concurrency = 1**. **Llama 3.3 70B** requires **78.06 GB** at 128K INT4 with FP16 KV cache (35.30 GB weights + 40.00 GB KV cache + 2.76 GB overhead), which fits tightly on an **80 GB GPU** ([A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)). Enabling **FP8 KV cache** cuts the 128K KV cache in half (from 40.00 GB to **20.00 GB**), bringing total VRAM down to **58.06 GB** and leaving ~22 GB of headroom.

### Why does Gemma 3 27B need 77.39 GB at 128K context—almost as much as Llama 3.3 70B?
**Direct answer:** **Gemma 3 27B IT** has `62 layers × 16 KV heads × 128 head_dim`, which is twice as many KV heads per layer as Llama 3.3 70B (`8 KV heads`). As a result, moving from 8K to 128K adds **+58.13 GB** of FP16 KV cache, pushing total INT4 VRAM from **19.26 GB** (fits on 24 GB) to **77.39 GB** (requires an **80 GB GPU**).

### What is the largest open-weight model that fits on a 32 GB RTX 5090 at 128K context?
**Direct answer:** Among flagship models in our dataset, **Qwen3-30B-A3B (MoE)** fits at **29.01 GB** (INT4, 128K, FP16 KV) and **Qwen3-14B** fits at **28.77 GB** on a single **32 GB [RTX 5090](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)**.

---

## 4. Related CloudGPU Resources

- **Interactive VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU Rental for LLM Inference & vLLM:** [LLM Inference](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [vLLM Hosting](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
