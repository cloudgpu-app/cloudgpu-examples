# Vision-Language Model (VLM) VRAM Guide: Qwen2.5-VL, InternVL3, Gemma 3, Llama 4 & LLaVA (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Single-GPU Tier Selection](./GPU-TIER-SELECTION-GUIDE.md) | [KV Cache & FP8 KV Guide](./KV-CACHE-VRAM-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). Multimodal Vision-Language Models (VLMs) combine a language backbone with a vision encoder. Because high-resolution images, multi-page documents, and video frames expand into hundreds or thousands of visual tokens, **32K context** is often a more realistic VRAM baseline than 8K for production VLM workloads.

All numbers below come directly from our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`), calculated with the exact formulas used by the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`Total VRAM = Weights + KV Cache + 1 GB + 5% Weights`).

---

## 1. 12 Open-Weight VLM VRAM Requirements (8K & 32K Context, Concurrency = 1)

| VLM Model | Params | 8K INT4 (GB) | 8K INT8 (GB) | 8K FP16 (GB) | 32K INT4 (GB) | 32K INT8 (GB) | 32K FP16 (GB) | Dedicated VRAM Page |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Llama 4 Maverick (17B×128E)** | 400.0B | 212.50 | 422.50 | 842.50 | 217.00 | 427.00 | 847.00 | [/vram/llama-4-maverick](https://cloudgpu.app/vram/llama-4-maverick) |
| **Llama 4 Scout (17B×16E)** | 109.0B | 59.73 | 116.95 | 231.40 | 64.22 | 121.45 | 235.90 | [/vram/llama-4-scout](https://cloudgpu.app/vram/llama-4-scout) |
| **InternVL3 78B** | 78.0B | 44.45 | 85.40 | 167.30 | 51.95 | 92.90 | 174.80 | [/vram/internvl3-78b](https://cloudgpu.app/vram/internvl3-78b) |
| **Qwen2.5-VL 72B Instruct** | 73.4B | 42.04 | 80.57 | 157.64 | 49.54 | 88.07 | 165.14 | [/vram/qwen2-5-vl-72b](https://cloudgpu.app/vram/qwen2-5-vl-72b) |
| **LLaVA 1.6 34B** | 34.8B | 21.14 | 39.41 | 75.95 | 26.77 | 45.04 | 81.58 | [/vram/llava-1-6-34b](https://cloudgpu.app/vram/llava-1-6-34b) |
| **Qwen2.5-VL 32B Instruct** | 33.5B | 20.59 | 38.17 | 73.35 | 26.59 | 44.17 | 79.35 | [/vram/qwen2-5-vl-32b](https://cloudgpu.app/vram/qwen2-5-vl-32b) |
| **Gemma 3 27B IT** | 27.4B | 19.26 | 33.64 | 62.41 | 30.88 | 45.27 | 74.04 | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Pixtral 12B** | 12.4B | 8.76 | 15.27 | 28.29 | 12.51 | 19.02 | 32.04 | [/vram/pixtral-12b](https://cloudgpu.app/vram/pixtral-12b) |
| **Gemma 3 12B** | 12.2B | 10.40 | 16.81 | 29.62 | 19.41 | 25.81 | 38.62 | [/vram/gemma-3-12b](https://cloudgpu.app/vram/gemma-3-12b) |
| **Qwen2.5-VL 7B Instruct** | 8.3B | 5.79 | 10.15 | 18.87 | 7.11 | 11.46 | 20.18 | [/vram/qwen2-5-vl-7b](https://cloudgpu.app/vram/qwen2-5-vl-7b) |
| **InternVL3 8B** | 8.1B | 5.69 | 9.94 | 18.45 | 7.00 | 11.25 | 19.76 | [/vram/internvl3-8b](https://cloudgpu.app/vram/internvl3-8b) |
| **Gemma 3 4B** | 4.3B | 4.32 | 6.58 | 11.09 | 7.51 | 9.77 | 14.28 | [/vram/gemma-3-4b](https://cloudgpu.app/vram/gemma-3-4b) |

*Note: Image preprocessing buffers and vision-encoder activations add a small runtime margin on top of language-backbone weights and KV cache. When serving multi-image or high-resolution OCR batches in vLLM or SGLang, leave at least 10–15% VRAM headroom or size for 32K context.*

---

## 2. Direct Answers to Common VLM VRAM Questions

### How much VRAM does Qwen2.5-VL 72B or InternVL3 78B need?
**Direct answer:**
- **Qwen2.5-VL 72B Instruct (73.4B):** Needs **42.04 GB** (8K) to **49.54 GB** (32K) in **INT4**, **80.57–88.07 GB** in **INT8/FP8**, and **157.64–165.14 GB** in **FP16**. For single-GPU serving at 32K context, use an **80 GB GPU** ([A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) for INT4, or a **141 GB [H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** for INT8/FP8.
- **InternVL3 78B (78.0B):** Needs **44.45 GB** (8K) to **51.95 GB** (32K) in **INT4**, **85.40–92.90 GB** in **INT8/FP8**, and **167.30–174.80 GB** in **FP16**.

### Which VLMs fit on a single 24 GB GPU (RTX 4090) vs a 32 GB / 48 GB GPU?
**Direct answer:**
- **24 GB ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** Runs **Qwen2.5-VL 7B** (20.18 GB) and **InternVL3 8B** (19.76 GB) in full **FP16 at 32K**, **Pixtral 12B** in **INT8 at 32K** (19.02 GB), and **Qwen2.5-VL 32B** (20.59 GB) / **Gemma 3 27B IT** (19.26 GB) in **INT4 at 8K**.
- **32 GB ([RTX 5090](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** Unlocks **Qwen2.5-VL 32B** (26.59 GB), **LLaVA 1.6 34B** (26.77 GB), and **Gemma 3 27B IT** (30.88 GB) in **INT4 at full 32K context** on a single card.
- **48 GB ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** Runs **Qwen2.5-VL 32B** (44.17 GB), **LLaVA 1.6 34B** (45.04 GB), and **Gemma 3 27B IT** (45.27 GB) in **INT8/FP8 at 32K**, or **Qwen2.5-VL 72B** (42.04 GB) in **INT4 at 8K**.

### Can Llama 4 Scout (109B) run on a single GPU?
**Direct answer:** Yes. **Llama 4 Scout (109B MoE)** requires **59.73 GB** (8K) to **64.22 GB** (32K) in **INT4**, which fits on a single **80 GB GPU** ([A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) or [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)). In **INT8/FP8**, it requires **116.95–121.45 GB**, fitting on a single **141 GB [H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)**.

---

## 3. Related CloudGPU Resources

- **Interactive VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU Rental for LLM Inference:** [https://cloudgpu.app/rent-gpu-for-llm-inference](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
