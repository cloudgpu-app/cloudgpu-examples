# Multi-GPU RTX 4090 (24GB/48GB) vs RTX 5090 (32GB) LLM Guide: 48GB–384GB Cluster Sizing (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [24GB vs 32GB Consumer GPU Guide](./CONSUMER-GPU-24GB-32GB-LLM-GUIDE.md) | [8× H100 vs H200 vs B200 Cluster Guide](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). Multi-GPU nodes built with **RTX 4090 24GB**, **RTX 5090 32GB**, and **RTX 4090 48GB** span **48 GB to 384 GB of total VRAM**, covering everything from **70B INT4/FP8** to **671B DeepSeek-R1/V3 in INT4 at 128K context** (`361.85 GB` on **8× RTX 4090 48GB**).

All numbers below come directly from our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`, single-user, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. How Many of the 100 Open-Weight LLMs Fit on Each Multi-GPU 4090/5090 Tier?

| Multi-GPU Configuration (Total VRAM) | INT4 / AWQ / GPTQ (8K / 32K / 128K) | FP8 / INT8 (8K / 32K / 128K) | FP16 / BF16 (8K / 32K / 128K) | Key Capacity Milestone |
|---|---|---|---|---|
| **2× RTX 4090 24GB (48 GB)** | **85 / 77 / 61** | **76 / 75 / 56** | **54 / 52 / 40** | Entry 70B INT4 8K (`40.56 GB`) & 32B FP8 32K (`37.44 GB`) |
| **2× RTX 5090 32GB (64 GB)** | **88 / 86 / 74** | **77 / 77 / 62** | **61 / 59 / 50** | Fits 70B–72B INT4 up to 32K (`48.06 GB`) with headroom |
| **4× RTX 4090 24GB / 2× RTX 4090 48GB (96 GB)** | **90 / 90 / 87** | **85 / 85 / 76** | **76 / 76 / 62** | Fits **70B–72B FP8 32K** (`85.13–87.34 GB`) & **32B FP16 32K** |
| **4× RTX 5090 32GB (128 GB)** | **91 / 90 / 90** | **88 / 88 / 85** | **77 / 77 / 76** | Fits **70B–72B FP8 128K** (`115.13–117.34 GB`) & **123B INT4 128K** |
| **8× RTX 4090 24GB / 4× RTX 4090 48GB (192 GB)** | **92 / 91 / 91** | **90 / 90 / 90** | **85 / 85 / 82** | Fits **70B–72B FP16 32K**, **123B–141B FP8 128K**, **235B INT4 128K** |
| **8× RTX 5090 32GB (256 GB)** | **95 / 94 / 93** | **91 / 91 / 90** | **88 / 88 / 88** | Fits **235B FP8 32K** (`253.62 GB`) & **355B–400B INT4 128K** |
| **8× RTX 4090 48GB (384 GB)** | **99 / 99 / 99** | **92 / 91 / 91** | **90 / 90 / 90** | Unlocks **DeepSeek-R1/V3 671B INT4 128K** (`361.85 GB`) |

---

## 2. Quick Selection Rules (Consumer / Workstation Multi-GPU)

- **2× RTX 4090 24GB (48 GB) or 2× RTX 5090 32GB (64 GB):** Best fit for **70B–72B INT4** (8K–32K) and **32B FP8/INT8** workloads.
- **4× RTX 4090 24GB / 2× RTX 4090 48GB (96 GB) or 4× RTX 5090 32GB (128 GB):** Unlocks **70B–72B FP8** up to **128K context** and **Llama 4 Scout / Mistral Large 123B INT4**.
- **8× RTX 4090 24GB / 4× RTX 4090 48GB (192 GB):** Matches single-B200 capacity (**192 GB**) for **70B FP16**, **123B–141B FP8 128K**, and **Qwen3-235B-A22B INT4 128K** (`147.88 GB`).
- **8× RTX 5090 32GB (256 GB) & 8× RTX 4090 48GB (384 GB):** Unlocks **355B–480B INT4** (`233–284 GB`) and **DeepSeek-R1/V3 671B INT4 128K** (`361.85 GB`, **99/100** models in INT4).

---

## 3. Deployment & Calculator Links

- **Rent RTX 4090 24GB:** [https://cloudgpu.app/rent-rtx-4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Rent RTX 4090 48GB:** [https://cloudgpu.app/rent-rtx-4090-48gb](https://cloudgpu.app/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Rent RTX 5090 32GB:** [https://cloudgpu.app/rent-rtx-5090](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
