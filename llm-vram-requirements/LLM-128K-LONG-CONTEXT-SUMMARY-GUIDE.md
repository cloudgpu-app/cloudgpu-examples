# 128K Long-Context Open-Weight LLM VRAM Summary (100 Models, 2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache Scaling (GQA vs MLA)](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.md) | [FP8 KV Savings Summary (c=4)](./LLM-FP8-KV-SAVINGS-SUMMARY-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). How much GPU VRAM do open-weight LLMs need at **128K context (`131,072` tokens, concurrency=1, FP16 KV cache)**, and how much of that memory is consumed by KV cache? From our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`), we generated a 15-row derived 128K long-context summary table ([`open_llm_vram_128k_long_context_summary.csv`](./open_llm_vram_128k_long_context_summary.csv) / [`.jsonl`](./open_llm_vram_128k_long_context_summary.jsonl)) across **All 100 Models** and 4 parameter tiers (`<=8B`, `9B-35B`, `36B-100B`, `>100B`) × **FP16, FP8, and INT4** (`Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. 128K Long-Context VRAM & KV Cache Share (INT4 / Q4, Concurrency = 1)

| Parameter Tier | Models | Median Total VRAM (GB) | Median KV Cache (GB) | Median KV Share (%) | Fits 24 GB | Fits 48 GB | Fits 80 GB | Fits 141 GB (H200) | Fits 192 GB (B200) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All 100 Models** | 100 | **33.60** | 20.00 | **63.5%** | **36** | **61** | **85** | **90** | **91** |
| **≤ 8B** | 28 | **15.34** | 13.50 | **75.7%** | **25** | **26** | **28** | **28** | **28** |
| **9B – 35B** | 47 | **33.60** | 24.00 | **64.1%** | **11** | **33** | **46** | **47** | **47** |
| **36B – 100B** | 10 | **78.06** | 40.00 | **50.9%** | 0 | **2** | **9** | **10** | **10** |
| **> 100B** | 15 | **235.00** | 23.50 | **12.6%** | 0 | 0 | **2** | **5** | **6** |

---

## 2. Precision Comparison Across All 100 Models at 128K Context

| Precision | Min VRAM (GB) | Median VRAM (GB) | Max VRAM (GB) | Median KV Share (%) | Fits 24 GB | Fits 48 GB | Fits 80 GB | Fits 141 GB | Fits 192 GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **FP16 / BF16 (16-bit)** | 3.53 | **64.56** | 2109.58 | 31.4% | 17 | 40 | 60 | 77 | 82 |
| **FP8 / INT8 (8-bit)** | 3.01 | **45.02** | 1059.58 | 47.4% | 27 | 56 | 75 | 88 | 90 |
| **INT4 / AWQ / GPTQ / Q4** | 2.76 | **33.60** | 534.58 | 63.5% | **36** | **61** | **85** | **90** | **91** |

---

## 3. Direct Answers to 128K Long-Context VRAM Questions

### Why does KV cache dominate VRAM at 128K context?
**Direct answer:** At 128K context with FP16 KV cache, KV cache alone accounts for a median of **63.5%** of total VRAM across all 100 models in INT4 (and **75.7%** for `≤8B` models, **64.1%** for `9B–35B`, and **50.9%** for `36B–100B`). Quantizing weights from FP16 to INT4 cuts weight memory by 4×, but leaves FP16 KV cache unchanged—so enabling **FP8 KV cache** is often required to fit 128K workloads on smaller GPUs.

### Which single GPU fits the majority of 100 open-weight LLMs at 128K context?
**Direct answer:** In INT4 at 128K context (concurrency=1), a single **48 GB GPU** ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) fits **61 / 100 models**, a single **80 GB GPU** ([A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) fits **85 / 100 models** (including `9 / 10` models in the `36B–100B` tier), and a single **141 GB H200** ([H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) fits **90 / 100 models** (`100%` of all models `≤100B`).

---

## 4. Related CloudGPU Resources

- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
