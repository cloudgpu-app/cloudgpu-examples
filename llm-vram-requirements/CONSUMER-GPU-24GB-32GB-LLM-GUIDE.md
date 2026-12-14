# 24GB vs 32GB Consumer GPU (RTX 4090 / RTX 5090) Open-Weight LLM Sizing Guide (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Single-GPU Tier Selection](./GPU-TIER-SELECTION-GUIDE.md) | [OOM Troubleshooting](./VRAM-OOM-TROUBLESHOOTING-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). Developers choosing between a **24 GB ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4))** and a **32 GB ([RTX 5090](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4))** GPU want to know exactly which open-weight LLMs fit on a single card at **8K** and **32K** context without CPU offloading.

All numbers below come directly from our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`) and **GPU-tier fit summary** (`open_llm_vram_gpu_fit_summary.csv`, concurrency = 1) using the reproducible formula: `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`.

---

## 1. 100-Model Dataset Coverage: 24GB vs 32GB Single GPU

| GPU Tier | INT4 (8K) | INT4 (32K) | FP8 / INT8 (8K) | FP8 / INT8 (32K) | FP16 / BF16 (8K) | FP16 / BF16 (32K) |
|---|---|---|---|---|---|---|
| **24 GB (RTX 4090)** | **76 / 100** | **61 / 100** | 54 / 100 | 49 / 100 | 38 / 100 | 35 / 100 |
| **32 GB (RTX 5090)** | **77 / 100** | **76 / 100** | 59 / 100 | 58 / 100 | 42 / 100 | 38 / 100 |

- **Key takeaway:** Stepping up from 24 GB to 32 GB unlocks **+15 additional models at 32K INT4** (`61 → 76`), specifically moving the entire **27B–32B class** from tight 8K-only operation into full 32K single-GPU operation.

---

## 2. Popular Open-Weight Models on 24GB vs 32GB (INT4 / Q4)

| Model | 8K Context (GB) | 32K Context (GB) | Fits 24GB (RTX 4090)? | Fits 32GB (RTX 5090)? | Dedicated VRAM Page |
|---|---|---|---|---|---|
| **Llama 3.1 8B** | **6.22** | **9.22** | Yes (8K & 32K) | Yes (8K & 32K) | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-8B** | **6.43** | **9.80** | Yes (8K & 32K) | Yes (8K & 32K) | [qwen3-8b](https://cloudgpu.app/vram/qwen3-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | **10.02** | **13.77** | Yes (8K & 32K) | Yes (8K & 32K) | [qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-14B** | **10.27** | **14.77** | Yes (8K & 32K) | Yes (8K & 32K) | [deepseek-r1-distill-qwen-14b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | **20.22** | **26.22** | 8K only | **Yes (8K & 32K)** | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-Coder-32B** | **20.22** | **26.22** | 8K only | **Yes (8K & 32K)** | [qwen2-5-coder-32b](https://cloudgpu.app/vram/qwen2-5-coder-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-32B** | **20.22** | **26.22** | 8K only | **Yes (8K & 32K)** | [deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** | **19.26** | **30.88** | 8K only | **Yes (8K & 32K)** | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. Deploy or Check Custom Context & Concurrency

- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Consumer & Workstation GPU Tiers:** [RTX 4090 (24GB)](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090 (32GB)](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S (48GB)](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
