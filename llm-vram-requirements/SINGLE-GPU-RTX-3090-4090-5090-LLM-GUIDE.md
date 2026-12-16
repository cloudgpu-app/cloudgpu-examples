# Single-GPU RTX 3090 (24GB) vs RTX 4090 (24GB) vs RTX 5090 (32GB) LLM Guide: 8B–32B Sizing (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Multi-GPU 4090 vs 5090 Guide](./MULTI-GPU-CONSUMER-4090-5090-LLM-GUIDE.md) | [Single-GPU Fit Matrix CSV](./open_llm_vram_single_gpu_fit_matrix.csv)

We are the **CloudGPU team** (`https://cloudgpu.app`). Both **RTX 3090** and **RTX 4090** provide **24 GB VRAM**, while **RTX 5090** steps up to **32 GB VRAM**—an extra **8 GB** that unlocks **+15 more open-weight LLMs at 32K context in INT4** (including **Qwen3-32B**, **DeepSeek-R1-Distill-Qwen-32B**, and **Gemma 3 27B IT**).

All numbers below come directly from our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`, single-user, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. How Many of the 100 Open-Weight LLMs Fit on 24GB vs 32GB Single GPUs?

| Single-GPU Tier (VRAM) | INT4 / AWQ / GPTQ (8K / 32K / 128K) | FP8 / INT8 (8K / 32K / 128K) | FP16 / BF16 (8K / 32K / 128K) | Key Capacity Milestone |
|---|---|---|---|---|
| **1× RTX 3090 / RTX 4090 (24 GB)** | **76 / 61 / 36** | **54 / 49 / 27** | **38 / 35 / 17** | Fits 32B INT4 at **8K** (`20.22 GB`) & 14B FP8 at **32K** (`21.54 GB`) |
| **1× RTX 5090 (32 GB)** | **77 / 76 / 45** | **59 / 58 / 39** | **42 / 38 / 26** | Unlocks **32B & 27B INT4 at 32K** (`26.22–30.88 GB`, **+15 models** vs 24 GB) |

---

## 2. Popular 8B–32B Models on 24GB (3090/4090) vs 32GB (5090)

| Model | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP16 8K (GB) | Single-GPU Fit Summary | Dedicated VRAM Page |
|---|---|---|---|---|---|---|---|
| **Llama 3.1 8B Instruct** | **6.22** | **9.22** | **10.43** | **13.43** | **18.86** | Fits FP16 8K & FP8 32K on 24 GB (3090/4090) | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | **10.02** | **13.77** | **17.79** | **21.54** | 33.33 | Fits FP8 32K on 24 GB (3090/4090) | [qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-30B-A3B (MoE)** | **17.76** | **20.01** | 33.77 | 36.02 | 65.80 | Fits INT4 32K on 24 GB (3090/4090) | [qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B IT** | **19.26** | **30.88** | 33.64 | 45.27 | 62.41 | 8K on 24 GB; **32K requires 32 GB (RTX 5090)** | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | **20.22** | **26.22** | 37.44 | 43.44 | 71.88 | 8K on 24 GB; **32K requires 32 GB (RTX 5090)** | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-32B** | **20.22** | **26.22** | 37.44 | 43.44 | 71.88 | 8K on 24 GB; **32K requires 32 GB (RTX 5090)** | [deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. Deployment & Calculator Links

- **Rent RTX 3090 24GB:** [https://cloudgpu.app/rent-rtx-3090](https://cloudgpu.app/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Rent RTX 4090 24GB:** [https://cloudgpu.app/rent-rtx-4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Rent RTX 5090 32GB:** [https://cloudgpu.app/rent-rtx-5090](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
