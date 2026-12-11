# Small LLM (1B–14B) High-Concurrency VRAM Guide for 24 GB & 32 GB GPUs (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache & FP8 KV Guide](./KV-CACHE-VRAM-GUIDE.md) | [Single-GPU Tier Selection](./GPU-TIER-SELECTION-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). Small open-weight LLMs (1B–14B parameters) have tiny weight footprints (0.5–7.4 GB in INT4), which makes it easy to underestimate their GPU VRAM requirements under **concurrent long-context serving**. At **32K–128K context with 4 concurrent users**, KV cache can exceed model weights by **5× to 30×**.

All numbers below come directly from our **100-model open-weight dataset** (`open_llm_vram_concurrency_fp8kv.csv`), calculated with the exact formulas used by the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`Total VRAM = Weights + KV Cache + 1 GB + 5% Weights`).

---

## 1. 10 Small LLMs (1B–14B) at Concurrency = 4 (INT4 Weights, FP16 vs FP8 KV)

| Small LLM | Params | INT4 Weights (GB) | 32K FP16 KV Total | 32K FP8 KV Total | 128K FP16 KV Total | 128K FP8 KV Total | Dedicated VRAM Page |
|---|---:|---:|---:|---:|---:|---:|---|
| **Qwen3-14B** | 14.8B | 7.40 | 28.77 GB | **18.77 GB** | 88.77 GB | 48.77 GB | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Phi-4 Reasoning (14B)** | 14.66B | 7.33 | 33.70 GB | **21.20 GB** | 108.70 GB | 58.70 GB | [/vram/phi-4-reasoning](https://cloudgpu.app/vram/phi-4-reasoning) |
| **Gemma 3 12B** | 12.2B | 6.10 | 55.41 GB | 31.41 GB | 199.41 GB | 103.41 GB | [/vram/gemma-3-12b](https://cloudgpu.app/vram/gemma-3-12b) |
| **Qwen3-8B** | 8.2B | 4.10 | **23.30 GB** | **14.30 GB** | 77.30 GB | 41.30 GB | [/vram/qwen3-8b](https://cloudgpu.app/vram/qwen3-8b) |
| **Llama 3.1 8B Instruct** | 8.03B | 4.01 | **21.22 GB** | **13.22 GB** | 69.22 GB | 37.22 GB | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen 2.5 7B Instruct** | 7.6B | 3.80 | **11.99 GB** | **8.49 GB** | 32.99 GB | **18.99 GB** | [/vram/qwen2-5-7b](https://cloudgpu.app/vram/qwen2-5-7b) |
| **Gemma 3 4B** | 4.3B | 2.15 | **20.26 GB** | **11.76 GB** | 71.26 GB | 37.26 GB | [/vram/gemma-3-4b](https://cloudgpu.app/vram/gemma-3-4b) |
| **Qwen3-4B** | 4.0B | 2.00 | **21.10 GB** | **12.10 GB** | 75.10 GB | 39.10 GB | [/vram/qwen3-4b](https://cloudgpu.app/vram/qwen3-4b) |
| **Llama 3.2 3B Instruct** | 3.21B | 1.60 | **16.69 GB** | **9.69 GB** | 58.69 GB | 30.69 GB | [/vram/llama-3-2-3b](https://cloudgpu.app/vram/llama-3-2-3b) |
| **Gemma 3 1B Instruct** | 1.0B | 0.50 | **4.78 GB** | **3.15 GB** | **14.53 GB** | **8.03 GB** | [/vram/gemma-3-1b](https://cloudgpu.app/vram/gemma-3-1b) |

*Bold values fit on a single **24 GB GPU** ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)).*

---

## 2. Direct Answers to Common Small-LLM Concurrency Questions

### Can a single 24 GB GPU (RTX 4090) serve 4 concurrent users on Qwen3-14B or Phi-4 Reasoning at 32K context?
**Direct answer:** Yes—with **FP8 KV cache** enabled (`--kv-cache-dtype fp8` in vLLM / SGLang) and **INT4 weights**:
- **Qwen3-14B (32K, concurrency = 4):** Drops from **28.77 GB** (FP16 KV) to **18.77 GB** (FP8 KV), fitting comfortably on a single **24 GB [RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)**.
- **Phi-4 Reasoning 14B (32K, concurrency = 4):** Drops from **33.70 GB** (FP16 KV) to **21.20 GB** (FP8 KV), fitting on a single **24 GB GPU**.

### Which 7B–8B model handles 128K context with 4 concurrent users on a single 24 GB GPU?
**Direct answer:** **Qwen 2.5 7B Instruct** (INT4 weights + FP8 KV) requires only **18.99 GB** total VRAM for **4 concurrent 128K sessions**—fitting on a single **24 GB GPU**. By contrast, **Llama 3.1 8B** (**37.22 GB**) and **Qwen3-8B** (**41.30 GB**) require a **48 GB GPU** ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)) for the same 128K concurrency = 4 workload even with FP8 KV.

### Why does Gemma 3 12B need more VRAM than Qwen3-14B at high concurrency?
**Direct answer:** Although **Gemma 3 12B** has smaller INT4 weights (**6.10 GB** vs **7.40 GB** for Qwen3-14B), its GQA attention layout uses more KV heads/layers per token. At **32K context and concurrency = 4**, Gemma 3 12B needs **55.41 GB** with FP16 KV (or **31.41 GB** with FP8 KV, fitting on a **32 GB [RTX 5090](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)**), compared to **28.77 GB** / **18.77 GB** for Qwen3-14B.

---

## 3. Related CloudGPU Resources

- **Interactive VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU Rental for LLM Inference & vLLM:** [LLM Inference](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [vLLM Hosting](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
