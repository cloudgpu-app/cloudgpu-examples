# Multi-GPU Cluster VRAM Coverage Summary Guide (2× / 4× / 8× Across 100 Open-Weight LLMs, 2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Multi-GPU Guide (2×/4×/8×)](./MULTI-GPU-GUIDE.md) | [8× H100 vs H200 vs B200 Cluster](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). How many additional open-weight LLMs do you unlock when scaling from a single GPU to **2×, 4×, or 8× GPUs**? From our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`), we generated a 54-row derived multi-GPU summary table ([`open_llm_vram_multi_gpu_summary.csv`](./open_llm_vram_multi_gpu_summary.csv) / [`.jsonl`](./open_llm_vram_multi_gpu_summary.jsonl)) measuring exact model coverage, newly unlocked models vs 1× GPU, and median VRAM headroom at **32K context** (`Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`, concurrency=1, FP16 KV cache).

---

## 1. INT4 / Q4 Multi-GPU Coverage Summary (32K Context, 100 Models)

| GPU Type | Cluster | Total VRAM (GB) | 1× GPU Fits | Cluster Fits | Newly Unlocked vs 1× | Median Headroom (GB) |
|---|---|---:|---:|---:|---:|---:|
| **RTX 4090 (24 GB)** | **2×** | 48 | 61 | **77** | +16 | 35.60 |
| **RTX 4090 (24 GB)** | **4×** | 96 | 61 | **90** | +29 | 81.24 |
| **RTX 4090 (24 GB)** | **8×** | 192 | 61 | **91** | +30 | 177.23 |
| **RTX 5090 (32 GB)** | **2×** | 64 | 76 | **86** | +10 | 49.35 |
| **RTX 5090 (32 GB)** | **4×** | 128 | 76 | **90** | +14 | 113.24 |
| **RTX 5090 (32 GB)** | **8×** | 256 | 76 | **94** | +18 | 241.04 |
| **L40S / RTX 4090 48GB** | **2×** | 96 | 77 | **90** | +13 | 81.24 |
| **L40S / RTX 4090 48GB** | **4×** | 192 | 77 | **91** | +14 | 177.23 |
| **L40S / RTX 4090 48GB** | **8×** | 384 | 77 | **99** | +22 | 367.67 |
| **A100 / H100 (80 GB)** | **2×** | 160 | 89 | **91** | +2 | 145.23 |
| **A100 / H100 (80 GB)** | **4×** | 320 | 89 | **95** | +6 | 305.03 |
| **A100 / H100 (80 GB)** | **8×** | 640 | 89 | **100** | +11 | 623.11 |
| **H200 (141 GB)** | **2×** | 282 | 91 | **95** | +4 | 267.03 |
| **H200 (141 GB)** | **4×** | 564 | 91 | **100** | +9 | 547.11 |
| **H200 (141 GB)** | **8×** | 1,128 | 91 | **100** | +9 | 1,111.11 |
| **B200 (192 GB)** | **2×** | 384 | 91 | **99** | +8 | 367.67 |
| **B200 (192 GB)** | **4×** | 768 | 91 | **100** | +9 | 751.11 |
| **B200 (192 GB)** | **8×** | 1,536 | 91 | **100** | +9 | 1,519.11 |

---

## 2. 8× Datacenter Cluster Comparison Across Precisions (32K Context)

| 8× Cluster | Total VRAM (GB) | FP16 / BF16 Fits | FP8 / INT8 Fits | INT4 / Q4 Fits |
|---|---:|---:|---:|---:|
| **8× A100 / H100 (80 GB)** | 640 | 91 / 100 | 95 / 100 | **100 / 100** |
| **8× H200 (141 GB)** | 1,128 | 95 / 100 | **100 / 100** | **100 / 100** |
| **8× B200 (192 GB)** | 1,536 | **99 / 100** | **100 / 100** | **100 / 100** |

---

## 3. Direct Answers to Multi-GPU Sizing Questions

### What is the smallest multi-GPU cluster that fits all 100 open-weight LLMs at 32K context?
**Direct answer:** In **INT4 / Q4**, **4× H200 (564 GB)**, **8× A100 / H100 (640 GB)**, or **4× B200 (768 GB)** fit **all 100 / 100 models** (including 1T-parameter Kimi K2). In **FP8 / INT8**, **8× H200 (1,128 GB)** or **8× B200 (1,536 GB)** fit **all 100 / 100 models**. For 99% coverage without datacenter 80GB+ GPUs, **8× L40S / RTX 4090 48GB (384 GB)** fits **99 / 100 models** in INT4.

### How much does scaling from 1× to 4× RTX 4090 or RTX 5090 unlock?
**Direct answer:** Moving from `1×` to **4× RTX 4090 (96 GB)** unlocks **+29 additional models** at 32K in INT4 (**61 → 90 models**, covering all 70B-class models with generous KV headroom). Scaling to **4× RTX 5090 (128 GB)** also reaches **90 / 100 models**, while **8× RTX 5090 (256 GB)** reaches **94 / 100 models**.

---

## 4. Related CloudGPU Resources

- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU Rental Pages:** [RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
