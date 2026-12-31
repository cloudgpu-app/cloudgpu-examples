# GPU VRAM Headroom Margin Summary: Tight Fit vs Safe Headroom Across 100 Open-Weight LLMs (2026)
[简体中文](./LLM-HEADROOM-MARGIN-SUMMARY-GUIDE.zh.md)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [OOM Troubleshooting Guide](./VRAM-OOM-TROUBLESHOOTING-GUIDE.md) | [Single-GPU Tier Coverage](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). Fitting an LLM into GPU VRAM on paper is not the same as running it safely in production. Using our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`), we generated an 18-row derived headroom summary table ([`open_llm_vram_headroom_margin_summary.csv`](./open_llm_vram_headroom_margin_summary.csv) / [`.jsonl`](./open_llm_vram_headroom_margin_summary.jsonl)) classifying every fitting single-GPU deployment on **24 GB, 48 GB, and 80 GB GPUs** into **tight fit (`< 4 GB` headroom)**, **moderate (`4–12 GB`)**, and **comfortable (`> 12 GB`)** across **8K, 32K, and 128K** context lengths (`Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`, concurrency=1, FP16 KV cache).

---

## 1. INT4 Single-GPU Headroom Margins (24 GB / 48 GB / 80 GB)

| Single GPU Tier | Context | Fitting Models | Tight Fit (`< 4 GB`) | Moderate (`4–12 GB`) | Comfortable (`> 12 GB`) | Tight-Fit Share | Median Headroom (GB) |
|---|---|---:|---:|---:|---:|---:|---:|
| **24 GB** (RTX 4090 / 3090) | **8K** | 76 | 10 | 15 | 51 | **13.16%** | 15.29 |
| **24 GB** (RTX 4090 / 3090) | **32K** | 61 | 3 | 20 | 38 | **4.92%** | 14.78 |
| **24 GB** (RTX 4090 / 3090) | **128K** | 36 | 9 | 14 | 13 | **25.00%** | 9.82 |
| **48 GB** (L40S / RTX 4090 48GB) | **8K** | 85 | 1 | 7 | 77 | **1.18%** | 38.11 |
| **48 GB** (L40S / RTX 4090 48GB) | **32K** | 77 | 0 | 0 | 77 | **0.00%** | 35.60 |
| **48 GB** (L40S / RTX 4090 48GB) | **128K** | 61 | 1 | 4 | 56 | **1.64%** | 26.90 |
| **80 GB** (A100 80GB / H100) | **8K** | 90 | 1 | 1 | 88 | **1.11%** | 69.88 |
| **80 GB** (A100 80GB / H100) | **32K** | 89 | 1 | 0 | 88 | **1.12%** | 65.25 |
| **80 GB** (A100 80GB / H100) | **128K** | 85 | 9 | 2 | 74 | **10.59%** | 51.23 |

---

## 2. Direct Answers to Headroom & OOM Risk Questions

### How often are 24 GB GPU deployments in the tight-fit (`< 4 GB` headroom) OOM danger zone?
**Direct answer:** In INT4 on a **24 GB GPU** ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)), **13.16%** of fitting models at 8K (`10 / 76`) and **25.00%** at 128K (`9 / 36`) have less than **4 GB of remaining headroom**. For those tight-fit workloads, CUDA graph capture or a second concurrent request can trigger OOM unless you lower `--gpu-memory-utilization`, cap `--max-model-len`, or enable FP8 KV cache.

### How much safer is a 48 GB or 80 GB GPU for long-context headroom?
**Direct answer:** Stepping up to a **48 GB GPU** ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) drops tight-fit share in INT4 to **0.00%** at 32K (`0 / 77`, median headroom `35.60 GB`) and **1.64%** at 128K (`1 / 61`, median headroom `26.90 GB`). On an **80 GB GPU** ([A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)), **88 of 89** fitting INT4 models at 32K have over 12 GB of headroom (median `65.25 GB`), while at 128K **10.59%** (`9 / 85`) sit under 4 GB headroom.

---

## 3. Related CloudGPU Resources

- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU Rental Pages:** [RTX 4090 (24 GB)](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S (48 GB)](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 80GB](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
