# Dense vs MoE & GQA vs MLA LLM VRAM Summary Guide (100 Open-Weight Models, 2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [MoE VRAM Guide](./MOE-VRAM-GUIDE.md) | [KV Cache Scaling (GQA vs MLA)](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). How differently do **Dense** models (80 models, all GQA) and **Mixture-of-Experts (MoE)** models (20 models: 13 GQA + 7 MLA) consume GPU VRAM across **8K, 32K, and 128K** context lengths? From our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`), we generated a 45-row derived summary table ([`open_llm_vram_architecture_summary.csv`](./open_llm_vram_architecture_summary.csv) / [`.jsonl`](./open_llm_vram_architecture_summary.jsonl)) comparing median total VRAM, KV cache share, and single-GPU fit counts across **24GB, 48GB, 80GB, and 192GB** GPUs (`Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`, concurrency=1, FP16 KV cache).

---

## 1. Dense (80 Models) vs MoE (20 Models) Overall VRAM Summary

| Architecture | Context | Precision | Median Total VRAM (GB) | Median KV Cache (GB) | Mean KV Share (%) | Fits 24 GB | Fits 48 GB | Fits 80 GB | Fits 192 GB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Dense (80)** | **8K** | FP16 / BF16 | 28.95 | 1.25 | 5.50% | 38 | 51 | 70 | 78 |
| **Dense (80)** | **8K** | FP8 / INT8 | 16.04 | 1.25 | 9.27% | 51 | 70 | 76 | 79 |
| **Dense (80)** | **8K** | INT4 / Q4 | 9.36 | 1.25 | 14.61% | **70** | **78** | **79** | **79** |
| **Dense (80)** | **32K** | FP16 / BF16 | 34.45 | 5.00 | 17.17% | 35 | 49 | 68 | 78 |
| **Dense (80)** | **32K** | FP8 / INT8 | 21.35 | 5.00 | 26.31% | 47 | 70 | 70 | 79 |
| **Dense (80)** | **32K** | INT4 / Q4 | 14.65 | 5.00 | 37.33% | **56** | **70** | **79** | **79** |
| **Dense (80)** | **128K** | FP16 / BF16 | 55.59 | 20.00 | 41.00% | 17 | 38 | 55 | 75 |
| **Dense (80)** | **128K** | FP8 / INT8 | 40.47 | 20.00 | 54.67% | 25 | 51 | 68 | 79 |
| **Dense (80)** | **128K** | INT4 / Q4 | 30.74 | 20.00 | **67.28%** | **33** | **54** | **76** | **79** |
| **MoE (20)** | **8K** | FP16 / BF16 | 272.85 | 0.75 | 0.50% | 0 | 3 | 5 | 7 |
| **MoE (20)** | **8K** | FP8 / INT8 | 137.50 | 0.75 | 0.98% | 3 | 6 | 7 | 11 |
| **MoE (20)** | **8K** | INT4 / Q4 | 69.83 | 0.75 | 1.88% | **6** | **7** | **11** | **13** |
| **MoE (20)** | **32K** | FP16 / BF16 | 276.31 | 3.00 | 1.94% | 0 | 3 | 5 | 7 |
| **MoE (20)** | **32K** | FP8 / INT8 | 140.97 | 3.00 | 3.72% | 2 | 5 | 7 | 11 |
| **MoE (20)** | **32K** | INT4 / Q4 | 73.30 | 3.00 | 6.88% | **5** | **7** | **10** | **12** |
| **MoE (20)** | **128K** | FP16 / BF16 | 290.19 | 12.00 | 7.10% | 0 | 2 | 5 | 7 |
| **MoE (20)** | **128K** | FP8 / INT8 | 158.25 | 12.00 | 12.67% | 2 | 5 | 7 | 11 |
| **MoE (20)** | **128K** | INT4 / Q4 | 92.62 | 12.00 | **20.98%** | **3** | **7** | **9** | **12** |

---

## 2. 128K Long-Context Breakdown: Dense (GQA) vs MoE (GQA) vs MoE (MLA)

| Architecture & KV Type | Models | Precision | Median Total VRAM (GB) | Median KV Cache (GB) | Mean KV Share (%) | Fits 24 GB | Fits 48 GB | Fits 80 GB | Fits 192 GB |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Dense (GQA)** | 80 | INT4 / Q4 | 30.74 | 20.00 | **67.28%** | 33 | 54 | 76 | 79 |
| **MoE (GQA)** | 13 | INT4 / Q4 | 79.65 | 23.00 | **26.94%** | 1 | 5 | 7 | 10 |
| **MoE (MLA)** | 7 | INT4 / Q4 | 361.85 | **8.58** | **9.91%** | 2 | 2 | 2 | 2 |

---

## 3. Direct Answers to Architecture VRAM Questions

### Why does KV cache dominate Dense models at 128K but not MoE models?
**Direct answer:** Because **all experts in an MoE model must stay loaded in VRAM** (driving high weight memory: median **69.83 GB** in INT4 at 8K vs **9.36 GB** for Dense), whereas **MLA (Multi-head Latent Attention)** compresses the KV cache dramatically. At 128K in INT4, KV cache accounts for an average of **67.28%** of total VRAM for Dense models, compared with **26.94%** for GQA MoE models and only **9.91%** (median **8.58 GB**) for MLA MoE models such as [DeepSeek-R1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) and [DeepSeek-V3](https://cloudgpu.app/vram/deepseek-v3?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### How many MoE models fit on a single 24GB, 80GB, or 192GB GPU?
**Direct answer:** Out of **20 open-weight MoE models** in our dataset (at 32K context, INT4): **5** fit on a single **24 GB GPU** ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)), **7** fit on **48 GB** ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)), **10** fit on **80 GB** ([A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)), and **12** fit on a single **192 GB** ([B200](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)). The remaining 8 frontier MoE models require multi-GPU clusters (such as `4×` or `8×` H100/H200/B200).

---

## 4. Related CloudGPU Resources

- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
