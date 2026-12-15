# Llama 3 & Llama 4 Full Family VRAM & GPU Deployment Guide (1B–405B & MoE Scout/Maverick, 2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [MoE VRAM Guide](./MOE-VRAM-GUIDE.md) | [Multi-GPU Guide](./MULTI-GPU-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). The **Meta Llama 3 & Llama 4** lineup spans **Dense models (Llama 3.2 1B/3B, Llama 3.1 8B/405B, Llama 3.3 70B)** and **Mixture-of-Experts (MoE) models** (`Llama 4 Scout 17B×16E` with 109B total parameters and `Llama 4 Maverick 17B×128E` with 400B total parameters). Because MoE inference still loads **all total parameters** into VRAM, GPU sizing follows total parameter count rather than active parameters.

All numbers below come directly from our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`, single-user, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. Llama 3 & Llama 4 VRAM Matrix (8K & 32K Context)

| Model | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP16 8K (GB) | Recommended GPU Configuration | Dedicated VRAM Page |
|---|---|---|---|---|---|---|---|
| **Llama 3.2 1B Instruct** | **1.90** | **2.65** | 2.55 | 3.30 | 3.85 | 1× 24GB ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [llama-3-2-1b](https://cloudgpu.app/vram/llama-3-2-1b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.2 3B Instruct** | **3.56** | **6.19** | 5.25 | 7.87 | 8.62 | 1× 24GB ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [llama-3-2-3b](https://cloudgpu.app/vram/llama-3-2-3b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 8B Instruct** | **6.22** | **9.22** | 10.43 | 13.43 | 18.86 | 1× 24GB ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B Instruct** | **40.56** | **48.06** | 77.63 | 85.13 | 151.76 | 1× 48GB ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4 8K) / 1× 80GB ([H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8 8K) / 1× 141GB ([H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8 32K) | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Scout (17B×16E MoE)** | **59.73** | **64.22** | **116.95** | **121.45** | 231.40 | 1× 80GB ([H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 1× 141GB ([H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [llama-4-scout](https://cloudgpu.app/vram/llama-4-scout?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Maverick (17B×128E MoE)** | **212.50** | **217.00** | **422.50** | **427.00** | 842.50 | 2× 141GB ([H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 4× 141GB ([H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) / 4× 192GB ([B200](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [llama-4-maverick](https://cloudgpu.app/vram/llama-4-maverick?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 405B Instruct** | **217.56** | **229.38** | **430.19** | **442.00** | 855.44 | 2× 141GB ([H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 4× 141GB ([H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) / 4× 192GB ([B200](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. Deployment & Calculator Links

- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
