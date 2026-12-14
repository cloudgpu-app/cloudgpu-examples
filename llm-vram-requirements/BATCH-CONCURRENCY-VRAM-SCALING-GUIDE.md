# Multi-User Concurrency & Batch Size LLM VRAM Scaling Guide (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache & FP8 KV Guide](./KV-CACHE-VRAM-GUIDE.md) | [OOM Troubleshooting](./VRAM-OOM-TROUBLESHOOTING-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). Model weights stay fixed as concurrency rises, while **KV cache scales linearly** with `concurrency × context_length`. Moving from 1 user to **4 concurrent users** at 32K context frequently pushes a deployment across a GPU VRAM tier unless **FP8 KV cache** (`--kv-cache-dtype fp8`) is enabled.

All numbers below come directly from our **100-model single-user dataset** (`open_llm_vram_dataset.csv`) and **1,200-row concurrency=4 FP16/FP8 KV dataset** (`open_llm_vram_concurrency_fp8kv.csv`) using: `Total VRAM = Weights + (KV Cache × Concurrency) + 1.0 GB + 5% × Weights`.

---

## 1. Concurrency = 1 vs Concurrency = 4 (FP8 Weights, 32K Context)

| Model | c=1 Total VRAM (GB) | c=4 FP16 KV (GB) | c=4 FP8 KV (GB) | VRAM Saved by FP8 KV | Single-GPU Tier Unlocked (c=4 FP8 KV) | Dedicated VRAM Page |
|---|---|---|---|---|---|---|
| **Llama 3.1 8B** | 13.43 | 25.43 (KV: 16.0) | **17.43** (KV: 8.0) | **8.00 GB** | **1× 24GB ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | 21.54 | 36.54 (KV: 20.0) | **26.54** (KV: 10.0) | **10.00 GB** | **1× 32GB ([RTX 5090](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** | 45.27 | 91.77 (KV: 62.0) | **60.77** (KV: 31.0) | **31.00 GB** | **1× 80GB ([H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [A100](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | 43.44 | 67.44 (KV: 32.0) | **51.44** (KV: 16.0) | **16.00 GB** | **1× 80GB ([H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [A100](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** | 85.13 | 115.13 (KV: 40.0) | **95.13** (KV: 20.0) | **20.00 GB** | **1× 141GB ([H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B** | 253.62 | 271.25 (KV: 23.5) | **259.50** (KV: 11.75) | **11.75 GB** | **2× 141GB ([H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) / 2× 192GB ([B200](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MLA)** | 707.69 | 714.13 (KV: 8.58) | **709.84** (KV: 4.29) | **4.29 GB** | **8× 141GB ([H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) / 4× 192GB ([B200](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. Key Architectural Takeaways for Production Concurrency

- **FP8 KV cache cuts concurrency pressure in half:** On **Llama 3.1 8B**, **Qwen3-14B**, and **Gemma 3 27B**, switching from FP16 KV to FP8 KV at `concurrency=4, 32K` keeps each model on a single **24 GB**, **32 GB**, or **80 GB** GPU instead of forcing a tier upgrade.
- **MLA vs GQA at 128K context (`concurrency=4`, FP8 weights):** **DeepSeek-R1** uses Multi-head Latent Attention (MLA), keeping 4-user 128K FP16 KV cache at just **34.31 GB** (`17.16 GB` with FP8 KV). By contrast, GQA dense models like **Llama 3.3 70B** require **160.0 GB** FP16 KV (`80.0 GB` FP8 KV) and **Gemma 3 27B** requires **248.0 GB** FP16 KV (`124.0 GB` FP8 KV) at 4× 128K.

---

## 3. Size Your Exact Concurrency & Deploy

- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
