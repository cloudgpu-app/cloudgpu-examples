# LLM Concurrency Overhead Summary: 1 → 4 Concurrent Users VRAM Jump (100 Open-Weight Models, 2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [FP8 KV Savings Summary (c=4)](./LLM-FP8-KV-SAVINGS-SUMMARY-GUIDE.md) | [Context Growth Summary (8K→128K)](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). How much extra GPU VRAM do you need when scaling an open-weight LLM from **1 user to 4 concurrent users**? Using our **100-model open-weight dataset** (`open_llm_vram_dataset.csv` and `open_llm_vram_concurrency_fp8kv.csv`), we generated a 20-row derived summary table ([`open_llm_vram_concurrency_overhead_summary.csv`](./open_llm_vram_concurrency_overhead_summary.csv) / [`.jsonl`](./open_llm_vram_concurrency_overhead_summary.jsonl)) quantifying the **concurrency 1 → 4 VRAM jump** in INT4 across **32K and 128K** context lengths with **FP16 vs FP8 KV cache** (`Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. Overall 100-Model Concurrency 1 → 4 VRAM Jump (INT4 Weights)

| Context | KV Cache Precision | Median c=1 VRAM (GB) | Median c=4 VRAM (GB) | Median Extra VRAM (GB) | Mean Increase (%) | Fits 24 GB (c=1 → c=4) | Fits 48 GB (c=1 → c=4) | Fits 80 GB (c=1 → c=4) |
|---|---|---:|---:|---:|---:|---|---|---|
| **32K** | **FP16 KV** | 16.89 | 33.60 | **+15.00** | **+93.72%** | 61 → **36** | 77 → **61** | 89 → **85** |
| **32K** | **FP8 KV** | 16.89 | 23.01 | **+5.00** | **+31.24%** | 61 → **56** | 77 → **76** | 89 → **88** |
| **128K** | **FP16 KV** | 33.60 | 95.75 | **+60.00** | **+174.06%** | 36 → **7** | 61 → **19** | 85 → **39** |
| **128K** | **FP8 KV** | 33.60 | 55.86 | **+20.00** | **+58.02%** | 36 → **18** | 61 → **43** | 85 → **62** |

---

## 2. Direct Answers to Concurrency Scaling Questions

### How much extra VRAM does 4 concurrent users require at 128K context?
**Direct answer:** Across all 100 models in INT4 with **FP16 KV cache**, scaling from 1 to 4 concurrent 128K sessions adds a median of **+60.00 GB** (an average **+174.06%** increase in total VRAM), dropping single **80 GB GPU** ([A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) compatibility from **85 models down to 39**.

### How much does FP8 KV cache mitigate concurrency overhead?
**Direct answer:** Switching to **FP8 KV cache** (`--kv-cache-dtype fp8` in vLLM / SGLang) cuts the median 1→4 concurrency penalty at 32K from **+15.00 GB** to **+5.00 GB** (keeping **56 of 61** models on a single **24 GB GPU** like [RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)), and at 128K from **+60.00 GB** to **+20.00 GB** (restoring single **48 GB [L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)** compatibility from **19 to 43 models** and **80 GB** from **39 to 62 models**).

---

## 3. Related CloudGPU Resources

- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU Rental for LLM Inference & vLLM:** [LLM Inference](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [vLLM Hosting](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
