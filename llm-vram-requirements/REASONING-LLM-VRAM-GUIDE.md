# Reasoning LLM VRAM Guide: DeepSeek-R1, QwQ-32B, Qwen3, GPT-OSS, Magistral & Phi-4 Reasoning (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache & FP8 KV Guide](./KV-CACHE-VRAM-GUIDE.md) | [Single-GPU Tier Selection](./GPU-TIER-SELECTION-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). Reasoning models generate long chain-of-thought (`<think>`) traces—often **8K to 32K+ output tokens per response**—before producing a final answer. Because those thinking tokens stay in the KV cache during generation, sizing reasoning models at **32K and 128K context** is essential to avoid out-of-memory (OOM) errors.

All numbers below come directly from our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`), calculated with the exact formulas used by the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`Total VRAM = Weights + KV Cache + 1 GB + 5% Weights`).

---

## 1. 12 Open-Weight Reasoning Models: 32K & 128K VRAM Requirements (Concurrency = 1)

| Reasoning Model | Params | 32K INT4 (GB) | 32K INT8 (GB) | 32K FP16 (GB) | 128K INT4 (GB) | 128K INT8 (GB) | Dedicated VRAM Page |
|---|---:|---:|---:|---:|---:|---:|---|
| **DeepSeek-R1 / R1-0528 (MoE)** | 671.0B | 355.42 | 707.69 | 1412.24 | 361.85 | 714.13 | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Qwen3-235B-A22B (MoE)** | 235.0B | 130.25 | 253.62 | 500.38 | 147.88 | 271.25 | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **GPT-OSS-120B (MoE)** | 116.8B | 64.57 | 125.89 | 248.53 | 71.32 | 132.64 | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **DeepSeek-R1-Distill-Llama-70B** | 70.6B | 48.06 | 85.13 | 159.26 | 78.06 | 115.13 | [/vram/deepseek-r1-distill-llama-70b](https://cloudgpu.app/vram/deepseek-r1-distill-llama-70b) |
| **QwQ-32B / R1-Distill-Qwen-32B** | 32.8B | 26.22 | 43.44 | 77.88 | 50.22 | 67.44 | [/vram/qwq-32b](https://cloudgpu.app/vram/qwq-32b) · [/vram/deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b) |
| **Qwen3-30B-A3B (MoE)** | 30.5B | 20.01 | 36.02 | 68.05 | 29.01 | 45.02 | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **Magistral Small 24B** | 24.0B | 18.60 | 31.20 | 56.40 | 33.60 | 46.20 | [/vram/magistral-small-24b](https://cloudgpu.app/vram/magistral-small-24b) |
| **gpt-oss-20b (MoE)** | 21.0B | 13.53 | 24.55 | 46.60 | 18.02 | 29.05 | [/vram/gpt-oss-20b](https://cloudgpu.app/vram/gpt-oss-20b) |
| **DeepSeek-R1-Distill-Qwen-14B** | 14.8B | 14.77 | 22.54 | 38.08 | 32.77 | 40.54 | [/vram/deepseek-r1-distill-qwen-14b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-14b) |
| **Phi-4 Reasoning (14B)** | 14.66B | 14.95 | 22.64 | 38.04 | 33.70 | 41.39 | [/vram/phi-4-reasoning](https://cloudgpu.app/vram/phi-4-reasoning) |
| **DeepSeek-R1-Distill-Llama-8B** | 8.0B | 9.20 | 13.40 | 21.80 | 21.20 | 25.40 | [/vram/deepseek-r1-distill-llama-8b](https://cloudgpu.app/vram/deepseek-r1-distill-llama-8b) |
| **DeepSeek-R1-Distill-Qwen-7B** | 7.6B | 6.74 | 10.73 | 18.71 | 11.99 | 15.98 | [/vram/deepseek-r1-distill-qwen-7b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-7b) |

---

## 2. Direct Answers to Common Reasoning Model VRAM Questions

### How much VRAM do QwQ-32B and DeepSeek-R1-Distill-Qwen-32B need for long thinking traces?
**Direct answer:** Both models share the 32.8B Qwen2.5 architecture. At **32K context**, they need **26.22 GB** in **INT4** (fits on a single **32 GB [RTX 5090](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)** or **48 GB [L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)**), **43.44 GB** in **INT8/FP8** (48 GB L40S), and **77.88 GB** in **FP16** (80 GB [A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)). At **128K context**, they need **50.22 GB** (INT4) or **67.44 GB** (INT8/FP8), both fitting on a single **80 GB GPU**.

### Which reasoning models fit on a single 24 GB GPU at 32K or 128K context?
**Direct answer:**
- **At 32K context (INT4, concurrency = 1):** **Qwen3-30B-A3B** (**20.01 GB**), **Magistral Small 24B** (**18.60 GB**), **Phi-4 Reasoning 14B** (**14.95 GB**), **DeepSeek-R1-Distill-Qwen-14B** (**14.77 GB**), and **gpt-oss-20b** (**13.53 GB**) all fit on a single **24 GB [RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)**.
- **At 128K context (INT4, concurrency = 1):** **gpt-oss-20b** (**18.02 GB**), **DeepSeek-R1-Distill-Llama-8B** (**21.20 GB**), and **DeepSeek-R1-Distill-Qwen-7B** (**11.99 GB**) fit on a single **24 GB GPU**.

### Why does DeepSeek-R1 (671B) barely grow in VRAM between 32K and 128K context?
**Direct answer:** DeepSeek-R1 uses **Multi-head Latent Attention (MLA)**, which compresses the KV cache into a low-rank latent vector (`kv_lora_rank = 512`, `qk_rope_head_dim = 64`). Going from **32K to 128K context** at concurrency = 1 adds only **6.43 GB** of KV cache (**355.42 GB → 361.85 GB** in INT4), whereas a dense GQA 70B model like **DeepSeek-R1-Distill-Llama-70B** adds **30.00 GB** (**48.06 GB → 78.06 GB**).

---

## 3. Related CloudGPU Resources

- **Interactive VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU Rental for LLM Inference & vLLM:** [LLM Inference](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [vLLM Hosting](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
