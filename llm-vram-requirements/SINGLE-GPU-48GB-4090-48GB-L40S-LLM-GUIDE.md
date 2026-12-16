# Single 48GB GPU LLM Guide: RTX 4090 48GB vs L40S 48GB (32B FP8 & 70B INT4 Sizing, 2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Single 3090 vs 4090 vs 5090 Guide](./SINGLE-GPU-RTX-3090-4090-5090-LLM-GUIDE.md) | [Single 80GB A100 vs H100 Guide](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). A single **48 GB GPU**—whether **RTX 4090 48GB** or **L40S 48GB**—is the entry single-card tier for **27B–32B models in FP8 at 32K context** (`36.02–45.27 GB`) and **70B–72B models in INT4 at 8K context** (`40.56–41.67 GB`).

All numbers below come directly from our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`, single-user, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. How Many of the 100 Open-Weight LLMs Fit on 1× 48GB GPU?

| Precision | 8K Context (≤ 48 GB) | 32K Context (≤ 48 GB) | 128K Context (≤ 48 GB) | Delta vs 1× 32GB RTX 5090 (8K / 32K) |
|---|---|---|---|---|
| **INT4 / AWQ / GPTQ (4-bit)** | **85 / 100** | **77 / 100** | **61 / 100** | +8 models / +1 model |
| **FP8 / INT8 (8-bit)** | **76 / 100** | **75 / 100** | **56 / 100** | **+17 models / +17 models** |
| **FP16 / BF16 (16-bit)** | **54 / 100** | **52 / 100** | **40 / 100** | +12 models / +14 models |

---

## 2. Representative 27B–72B Models Unlocked on 1× 48GB GPU

| Model | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | Single 48GB GPU Fit Summary | Dedicated VRAM Page |
|---|---|---|---|---|---|---|
| **Gemma 3 27B IT** | **19.26** | **30.88** | **33.64** | **45.27** | Fits **FP8 up to 32K** on 1× 48GB | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-30B-A3B (MoE)** | **17.76** | **20.01** | **33.77** | **36.02** | Fits **FP8 up to 32K** with ~12 GB headroom | [qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | **20.22** | **26.22** | **37.44** | **43.44** | Fits **FP8 up to 32K** on 1× 48GB | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-32B** | **20.22** | **26.22** | **37.44** | **43.44** | Fits **FP8 up to 32K** on 1× 48GB | [deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B Instruct** | **40.56** | 48.06 | 77.63 | 85.13 | Fits **INT4 8K** on 1× 48GB (32K needs 80GB or FP8 KV) | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B-Instruct** | **41.67** | 49.17 | 79.84 | 87.34 | Fits **INT4 8K** on 1× 48GB (32K needs 80GB or FP8 KV) | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. Deployment & Calculator Links

- **Rent RTX 4090 48GB:** [https://cloudgpu.app/rent-rtx-4090-48gb](https://cloudgpu.app/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Rent L40S 48GB:** [https://cloudgpu.app/rent-l40s](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
