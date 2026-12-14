# L40S (48GB) Open-Weight LLM VRAM Sizing Guide (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [24GB vs 32GB Consumer GPU](./CONSUMER-GPU-24GB-32GB-LLM-GUIDE.md) | [H100 vs H200 vs B200](./DATACENTER-GPU-H100-H200-B200-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). A single **48 GB ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4))** bridges consumer 24–32 GB GPUs and 80 GB data-center GPUs, running **85/100** open-weight models at 8K INT4 and **75/100** at 32K FP8 on one card.

All numbers below come directly from our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`) and **GPU-tier fit summary** (`open_llm_vram_gpu_fit_summary.csv`, concurrency = 1) using the reproducible formula: `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`.

---

## 1. 100-Model Single-GPU Coverage on 48GB (L40S)

| Precision | 8K Context | 32K Context | 128K Context |
|---|---|---|---|
| **INT4 / AWQ / Q4 (4-bit)** | **85 / 100** | **77 / 100** | **61 / 100** |
| **FP8 / INT8 (8-bit)** | **76 / 100** | **75 / 100** | 56 / 100 |
| **FP16 / BF16 (16-bit)** | 54 / 100 | 52 / 100 | 40 / 100 |

---

## 2. High-Value 27B–72B Models on 1× 48GB (L40S)

| Model | Precision | 8K Context (GB) | 32K Context (GB) | 1× L40S (48GB) Fit | Dedicated VRAM Page |
|---|---|---|---|---|---|
| **Gemma 3 27B** | FP8 / INT8 | **33.64** | **45.27** | **Yes (8K & 32K)** | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | FP8 / INT8 | **37.44** | **43.44** | **Yes (8K & 32K)** | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-32B** | FP8 / INT8 | **37.44** | **43.44** | **Yes (8K & 32K)** | [deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** | INT4 / Q4 | **40.56** | 48.06 (needs FP8 KV) | **Yes (8K; 32K with FP8 KV)** | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B** | INT4 / Q4 | **41.67** | 49.17 (needs FP8 KV) | **Yes (8K; 32K with FP8 KV)** | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

- **Tip for 70B INT4 at 32K on 48GB:** Enabling `--kv-cache-dtype fp8` in vLLM cuts the 32K KV cache in half, bringing both **Llama 3.3 70B INT4** and **Qwen2.5-72B INT4** comfortably under 48 GB.

---

## 3. Deploy L40S or Check Custom Workloads

- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Rent L40S (48GB):** [https://cloudgpu.app/rent-l40s](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
