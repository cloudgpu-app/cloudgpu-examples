# Data Center GPU Sizing Guide: H100 (80GB) vs H200 (141GB) vs B200 (192GB) for Open-Weight LLMs (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Tensor Parallelism (TP=2/4/8)](./MULTI-GPU-TENSOR-PARALLELISM-GUIDE.md) | [Flagship VRAM Comparison](./FLAGSHIP-LLM-VRAM-COMPARISON.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). Engineering teams deploying 70B–671B open-weight LLMs often compare single-card and multi-card capacity across **80 GB ([H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4))**, **141 GB ([H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4))**, and **192 GB ([B200](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4))** GPUs.

All numbers below come directly from our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`) and **GPU-tier fit summary** (`open_llm_vram_gpu_fit_summary.csv`, concurrency = 1) using the reproducible formula: `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`.

---

## 1. 100-Model Single-GPU Coverage: 80GB vs 141GB vs 192GB

| GPU Tier | INT4 (8K / 32K / 128K) | FP8 / INT8 (8K / 32K / 128K) | FP16 / BF16 (8K / 32K / 128K) |
|---|---|---|---|
| **80 GB (A100 / H100)** | 90 / 89 / 85 | 83 / 77 / 75 | 75 / 73 / 60 |
| **141 GB (H200)** | 91 / 91 / 90 | 89 / 88 / 88 | 77 / 77 / 77 |
| **192 GB (B200)** | **92 / 91 / 91** | **90 / 90 / 90** | **85 / 85 / 82** |

---

## 2. What Each Tier Unlocks on a Single GPU (No Tensor Parallelism Needed)

- **80 GB ([A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)):**
  - Runs **Llama 3.3 70B** at **FP8 8K** (**77.63 GB**) or **INT4 128K** (**78.06 GB**).
  - Runs **Gemma 3 27B** at **FP16 32K** (**74.04 GB**) or **INT4 128K** (**77.39 GB**).
- **141 GB ([H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)):**
  - Unlocks **+11 models at 32K FP8** (`77 → 88`) and **+17 models at 128K FP16** (`60 → 77`) vs 80 GB.
  - Runs **Llama 3.3 70B FP8 at full 128K** (**115.13 GB**) and **Qwen3-235B-A22B INT4 up to 32K** (**130.25 GB**) on **1× GPU**.
- **192 GB ([B200](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)):**
  - Unlocks **+22 models at 128K FP16** (`60 → 82`) vs 80 GB.
  - Runs **Llama 3.3 70B FP16 at full 128K** (**189.26 GB**) and **Qwen3-235B-A22B INT4 at full 128K** (**147.88 GB**) on **1× GPU**.
  - Cuts multi-GPU cluster size in half for **DeepSeek-R1 671B**: **2× B200** for INT4 (355.42 GB at 32K) and **4× B200** for FP8 (707.69 GB at 32K).

---

## 3. Plan Your Data Center GPU Deployment

- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Data Center GPU Tiers:** [A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 (80GB)](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 (141GB)](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 (192GB)](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
