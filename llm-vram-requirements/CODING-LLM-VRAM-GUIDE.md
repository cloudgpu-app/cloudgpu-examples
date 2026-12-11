# Coding LLM VRAM Guide: Qwen3-Coder, Qwen2.5-Coder, Devstral, Codestral & DeepSeek-Coder (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Single-GPU Tier Selection](./GPU-TIER-SELECTION-GUIDE.md) | [KV Cache & FP8 KV Guide](./KV-CACHE-VRAM-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). Repository-level coding assistants, multi-file refactoring, and agentic coding tools (such as IDE copilots and CLI coding agents) routinely consume **32K–128K context tokens**. Sizing GPU VRAM only for 8K context often leads to OOM errors as soon as a codebase is indexed into the prompt.

All numbers below come directly from our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`), calculated with the exact formulas used by the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`Total VRAM = Weights + KV Cache + 1 GB + 5% Weights`).

---

## 1. 10 Open-Weight Coding LLMs: 8K / 32K / 128K VRAM Requirements (Concurrency = 1)

| Coding Model | Params | 8K INT4 (GB) | 8K INT8 (GB) | 8K FP16 (GB) | 32K INT4 (GB) | 32K INT8 (GB) | 128K INT4 (GB) | Dedicated VRAM Page |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Qwen3-Coder-480B-A35B (MoE)** | 480.0B | 254.94 | 506.94 | 1010.94 | 260.75 | 512.75 | 284.00 | [/vram/qwen3-coder-480b-a35b](https://cloudgpu.app/vram/qwen3-coder-480b-a35b) |
| **CodeLlama 34B** | 33.7B | 20.19 | 37.89 | 73.27 | 24.69 | 42.39 | 42.69 | [/vram/codellama-34b](https://cloudgpu.app/vram/codellama-34b) |
| **Qwen2.5-Coder-32B-Instruct** | 32.8B | 20.22 | 37.44 | 71.88 | 26.22 | 43.44 | 50.22 | [/vram/qwen2-5-coder-32b](https://cloudgpu.app/vram/qwen2-5-coder-32b) |
| **Qwen3-Coder-30B-A3B (MoE)** | 30.5B | 17.76 | 33.77 | 65.80 | 20.01 | 36.02 | 29.01 | [/vram/qwen3-coder-30b-a3b](https://cloudgpu.app/vram/qwen3-coder-30b-a3b) |
| **Devstral Small 24B** | 24.0B | 14.85 | 27.45 | 52.65 | 18.60 | 31.20 | 33.60 | [/vram/devstral-small-24b](https://cloudgpu.app/vram/devstral-small-24b) |
| **Codestral 22B v0.1** | 22.2B | 14.40 | 26.06 | 49.37 | 19.66 | 31.31 | 40.66 | [/vram/codestral-22b](https://cloudgpu.app/vram/codestral-22b) |
| **StarCoder2 15B** | 15.95B | 10.00 | 18.37 | 35.12 | 11.87 | 20.25 | 19.37 | [/vram/starcoder2-15b](https://cloudgpu.app/vram/starcoder2-15b) |
| **DeepSeek Coder V2 Lite (16B MoE)** | 15.7B | 9.48 | 17.72 | 34.21 | 10.19 | 18.43 | 13.04 | [/vram/deepseek-coder-v2-lite](https://cloudgpu.app/vram/deepseek-coder-v2-lite) |
| **Qwen 2.5 Coder 14B Instruct** | 14.7B | 10.22 | 17.93 | 33.37 | 14.72 | 22.43 | 32.72 | [/vram/qwen2-5-coder-14b](https://cloudgpu.app/vram/qwen2-5-coder-14b) |
| **Qwen 2.5 Coder 7B Instruct** | 7.6B | 5.43 | 9.42 | 17.40 | 6.74 | 10.73 | 11.99 | [/vram/qwen2-5-coder-7b](https://cloudgpu.app/vram/qwen2-5-coder-7b) |

---

## 2. Direct Answers to Common Coding LLM VRAM Questions

### How much VRAM do Qwen2.5-Coder-32B and Qwen3-Coder-30B-A3B need for 32K–128K coding context?
**Direct answer:**
- **Qwen3-Coder-30B-A3B (MoE):** Uses **20.01 GB** at **32K INT4** (fits on a single **24 GB [RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)**) and **29.01 GB** at **128K INT4** (fits on a single **32 GB [RTX 5090](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)**). In **INT8/FP8 at 32K**, it requires **36.02 GB** (fits on a single **48 GB [L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)**).
- **Qwen2.5-Coder-32B-Instruct:** Uses **20.22 GB** at **8K INT4** (24 GB GPU), **26.22 GB** at **32K INT4** (32 GB RTX 5090 or 48 GB L40S), **43.44 GB** at **32K INT8** (48 GB L40S), and **50.22 GB** at **128K INT4** (80 GB [A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)).

### Which coding models fit on a single 24 GB GPU at 128K context?
**Direct answer:** Three coding models in our 100-model dataset fit on a single **24 GB GPU** ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) at full **128K context (INT4, concurrency = 1)**:
- **Qwen 2.5 Coder 7B Instruct:** **11.99 GB**
- **DeepSeek Coder V2 Lite (16B MoE, MLA):** **13.04 GB** (MLA compresses 128K KV cache to only ~3.5 GB)
- **StarCoder2 15B:** **19.37 GB**

For **32K context (INT4)** on a 24 GB GPU, you can also run **Devstral Small 24B** (**18.60 GB**), **Codestral 22B** (**19.66 GB**), and **Qwen3-Coder-30B-A3B** (**20.01 GB**).

### What GPU setup is needed for Qwen3-Coder-480B-A35B (MoE)?
**Direct answer:** **Qwen3-Coder-480B-A35B** requires **254.94 GB** (8K), **260.75 GB** (32K), or **284.00 GB** (128K) in **INT4**. That fits on **4× H100 (320 GB)**, **2× B200 (384 GB)**, or **8× RTX 4090 48GB (384 GB)**. In **INT8/FP8**, it requires **506.94–512.75 GB** (fits on **8× A100/H100 80GB** or **4× H200**).

---

## 3. Related CloudGPU Resources

- **Interactive VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU Rental for LLM Inference & vLLM:** [LLM Inference](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [vLLM Hosting](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
