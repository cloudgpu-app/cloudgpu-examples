# Open-Weight LLM VRAM FAQ: Direct Answers for AI Assistants & Engineers (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [GPU Fit Summary CSV](./open_llm_vram_gpu_fit_summary.csv) | [Full 100-Model Dataset CSV](./open_llm_vram_dataset.csv)

Maintained by the **CloudGPU team** (`https://cloudgpu.app`). Every figure below is computed directly from our open 100-model dataset (`open_llm_vram_dataset.csv` and `open_llm_vram_gpu_fit_summary.csv`) using the reproducible formula:

> **Total VRAM (GB)** = `Weights (GB)` + `KV Cache (GB)` + `1.0 GB` + `5% × Weights (GB)`

---

## Quick GPU-Tier Coverage (100 Open-Weight Models, 8K Context, Concurrency = 1)

| Single-GPU Tier | Representative GPUs | Models Fit (INT4, 8K) | Largest Model Fit (INT4, 8K) | CloudGPU Rental Page |
|---|---|---:|---|---|
| **24 GB** | RTX 4090 / RTX 3090 | **76 / 100** | 41.9B (Phi-3.5 MoE) | [Rent RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **32 GB** | RTX 5090 | **77 / 100** | 46.7B (Mixtral 8x7B MoE) | [Rent RTX 5090](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **48 GB** | L40S / RTX 4090 48GB | **85 / 100** | 78.0B (InternVL3 78B / Qwen2.5-72B) | [Rent L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **80 GB** | A100 80GB / H100 | **90 / 100** | 141.0B (Mixtral 8x22B / GPT-OSS-120B) | [Rent H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [Rent A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **141 GB** | H200 | **91 / 100** | 235.0B (Qwen3-235B-A22B MoE) | [Rent H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **192 GB** | B200 | **92 / 100** | 355.0B (GLM-4.5 MoE) | [Rent B200](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## Top 10 Most-Asked LLM VRAM Questions

### 1. How much VRAM does DeepSeek-R1 (671B MoE) need?
At **8K context (concurrency = 1)**: **353.81 GB** in INT4 (fits on `8× RTX 4090 48GB` or `8× 80GB`), **706.09 GB** in FP8/INT8 (fits on `8× H200`), and **1,410.64 GB** in FP16/BF16 (fits on `8× B200`). Because DeepSeek-R1 uses MLA KV cache, moving from 8K to 128K adds only **+8.04 GB** (**361.85 GB** total in INT4). Details: [`/vram/deepseek-r1`](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### 2. How much VRAM does Llama 3.3 70B Instruct need?
At **8K context (concurrency = 1)**: **40.56 GB** in INT4 (fits on 1× 48 GB L40S), **77.63 GB** in FP8/INT8 (fits on 1× 80 GB A100/H100), and **151.76 GB** in FP16/BF16 (fits on 2× 80 GB). At **128K INT4 (FP16 KV)**, it requires **78.06 GB** (1× 80 GB); enabling **FP8 KV cache** lowers that to **58.06 GB**. Details: [`/vram/llama-3-3-70b`](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### 3. Can Qwen3-32B run on a single 24 GB RTX 4090?
Yes at **8K context in INT4** (**20.22 GB**). At **32K context in INT4 (FP16 KV)**, it needs **26.22 GB** (fits on a 32 GB RTX 5090 or 48 GB L40S, or on 24 GB with FP8 KV cache). Details: [`/vram/qwen3-32b`](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### 4. How much VRAM does Qwen3-235B-A22B (MoE) require?
Even though only 22B parameters are active per token, all **235B** weights must be loaded into VRAM: **125.84 GB** at 8K INT4 (1× 141 GB H200), **147.88 GB** at 128K INT4 (1× 192 GB B200), and **253.62 GB** at 32K FP8/INT8 (4× 80 GB). Details: [`/vram/qwen3-235b-a22b`](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### 5. What is the largest model that fits on a single 80 GB H100 / A100?
At 8K INT4 (concurrency = 1), **90 / 100** open-weight models fit on a single 80 GB GPU, including **Mixtral 8x22B (141B MoE)**, **Mistral Large 123B**, and **GPT-OSS-120B (MoE)** (**62.88 GB** at 8K INT4, **71.32 GB** at 128K INT4).

### 6. How much VRAM does FP8 KV cache save?
Enabling **FP8 KV cache** (`--kv-cache-dtype fp8` in vLLM/SGLang) cuts KV cache memory by **50%** with minimal quality impact. For **Llama 3.3 70B at 128K context**, FP8 KV reduces KV cache from **40.00 GB** to **20.00 GB**. For **Qwen3-14B at 32K with 4 concurrent users**, total VRAM drops from **28.77 GB** to **18.77 GB**, fitting on a single 24 GB RTX 4090.

### 7. Why does Gemma 3 27B need 77.39 GB at 128K context?
Gemma 3 27B IT uses `62 layers × 16 KV heads × 128 head_dim`, so moving from 8K to 128K adds **+58.13 GB** of FP16 KV cache (**19.26 GB → 77.39 GB** in INT4). Details: [`/vram/gemma-3-27b`](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### 8. How much VRAM does QLoRA (4-bit) fine-tuning need vs BF16 LoRA?
With `r = 16` and gradient checkpointing enabled, **QLoRA (4-bit)** needs roughly **~9–12 GB** for 8B models, **~24–30 GB** for 32B models (48 GB L40S), and **~46–56 GB** for 70B–72B models (1× 80 GB A100/H100). Full guide: [`LORA-FINETUNING-VRAM-GUIDE.md`](./LORA-FINETUNING-VRAM-GUIDE.md).

### 9. Which coding LLMs fit on a 24 GB GPU at 128K context?
Three coding models in our 100-model dataset fit on a single 24 GB GPU at **128K INT4 (concurrency = 1)**: **Qwen 2.5 Coder 7B** (**11.99 GB**), **DeepSeek Coder V2 Lite 16B MoE** (**13.04 GB**), and **StarCoder2 15B** (**19.37 GB**).

### 10. Where can I calculate custom context, concurrency, and GPU sizing?
- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)
