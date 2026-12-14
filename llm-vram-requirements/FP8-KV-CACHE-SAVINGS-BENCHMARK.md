# FP8 vs FP16 KV Cache VRAM Savings Benchmark (100 Open-Weight LLMs, 2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Batch & Concurrency Scaling](./BATCH-CONCURRENCY-VRAM-SCALING-GUIDE.md) | [KV Cache & FP8 KV Guide](./KV-CACHE-VRAM-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). Quantizing the KV cache from **FP16** to **FP8** (`--kv-cache-dtype fp8` in vLLM / SGLang) cuts KV cache memory by **50%** without changing model weights. Across our **100-model open-weight dataset** at **concurrency = 4**, enabling FP8 KV cache unlocks up to **+21 additional models on a single 80GB GPU (128K FP8)** and **+20 additional models on a single 24GB GPU (32K INT4)**.

All counts below come directly from `open_llm_vram_concurrency_summary.csv` (36 rows: 6 GPU tiers × 3 precisions × 2 contexts, derived from `open_llm_vram_concurrency_fp8kv.csv`).

---

## 1. Extra Models Unlocked on 1× GPU by Enabling FP8 KV Cache (`concurrency = 4`)

| Single-GPU Tier | 32K INT4 (FP16 KV → FP8 KV) | 32K FP8 (FP16 KV → FP8 KV) | 128K FP8 (FP16 KV → FP8 KV) | Rent GPU |
|---|---|---|---|---|
| **24 GB (RTX 4090)** | 36 → **56** (**+20**) | 27 → **39** (**+12**) | 6 → **16** (**+10**) | [rent-rtx-4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **32 GB (RTX 5090)** | 45 → **62** (**+17**) | 39 → **50** (**+11**) | 8 → **21** (**+13**) | [rent-rtx-5090](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **48 GB (L40S)** | 61 → **76** (**+15**) | 56 → **61** (**+5**) | 19 → **36** (**+17**) | [rent-l40s](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **80 GB (H100 / A100)** | 85 → **88** (**+3**) | 75 → **77** (**+2**) | 36 → **57** (**+21**) | [rent-h100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [rent-a100-80gb](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **141 GB (H200)** | 90 → **91** (**+1**) | 88 → **88** (+0) | 60 → **75** (**+15**) | [rent-h200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **192 GB (B200)** | 91 → **91** (+0) | 90 → **90** (+0) | 72 → **87** (**+15**) | [rent-b200](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. When FP8 KV Cache Delivers the Biggest Impact

- **Consumer 24–32 GB GPUs at 32K context:** At `concurrency=4, 32K INT4`, FP8 KV unlocks **+20 models on 24 GB** and **+17 models on 32 GB**, turning single-user setups into 4-user deployments on the same card.
- **Data-center 80–192 GB GPUs at 128K context:** At `concurrency=4, 128K FP8`, KV cache dominates total VRAM; FP8 KV unlocks **+21 models on 80 GB**, **+15 on 141 GB**, and **+15 on 192 GB**.

---

## 3. Verify Your Workload & Deploy

- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
