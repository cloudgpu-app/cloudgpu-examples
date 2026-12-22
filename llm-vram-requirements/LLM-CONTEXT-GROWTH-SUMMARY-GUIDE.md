# Open-Weight LLM VRAM Growth Across Context Lengths: 8K vs 32K vs 128K (100 Models, 2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [128K Long-Context Summary](./LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.md) | [KV Cache Scaling (GQA vs MLA)](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). How much extra GPU VRAM does scaling context length from **8K (`8,192`) → 32K (`32,768`) → 128K (`131,072`)** tokens add for open-weight LLMs, and how many models drop off a 24 GB, 48 GB, or 80 GB single GPU? From our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`), we generated a 15-row derived context-growth summary table ([`open_llm_vram_context_growth_summary.csv`](./open_llm_vram_context_growth_summary.csv) / [`.jsonl`](./open_llm_vram_context_growth_summary.jsonl)) across **All 100 Models** and 4 parameter tiers (`<=8B`, `9B-35B`, `36B-100B`, `>100B`) × **FP16, FP8, and INT4** (`concurrency=1`, FP16 KV cache, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. VRAM Growth from 8K → 32K → 128K (INT4 / Q4, Concurrency = 1)

| Parameter Tier | Models | Median 8K (GB) | Median 32K (GB) | Median 128K (GB) | Median +Δ 8K→32K | Median +Δ 8K→128K | 24 GB Fit (8K→32K→128K) | 48 GB Fit (8K→32K→128K) | 80 GB Fit (8K→32K→128K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All 100 Models** | 100 | **10.34** | **16.89** | **33.60** | +3.75 GB (+29.4%) | +18.75 GB (+147.0%) | **76 → 61 → 36** | **85 → 77 → 61** | **90 → 89 → 85** |
| **≤ 8B** | 28 | **4.12** | **6.72** | **15.34** | +2.53 GB (+48.8%) | +12.66 GB (+243.8%) | **28 → 28 → 25** | **28 → 28 → 26** | **28 → 28 → 28** |
| **9B – 35B** | 47 | **12.40** | **17.45** | **33.60** | +4.50 GB (+30.1%) | +22.50 GB (+150.7%) | **47 → 33 → 11** | **47 → 47 → 33** | **47 → 47 → 46** |
| **36B – 100B** | 10 | **40.56** | **48.06** | **78.06** | +7.50 GB (+18.2%) | +37.50 GB (+91.2%) | **1 → 0 → 0** | **10 → 2 → 2** | **10 → 10 → 9** |
| **> 100B** | 15 | **212.50** | **217.00** | **235.00** | +4.41 GB (+2.7%) | +22.04 GB (+13.4%) | 0 → 0 → 0 | 0 → 0 → 0 | **5 → 4 → 2** |

---

## 2. Precision Comparison Across All 100 Models (8K → 32K → 128K)

| Precision | Median 8K (GB) | Median 32K (GB) | Median 128K (GB) | Median Growth 8K→32K | Median Growth 8K→128K | 24 GB Fit (8K→128K) | 48 GB Fit (8K→128K) | 80 GB Fit (8K→128K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **FP16 / BF16 (16-bit)** | 34.66 | 38.37 | 64.56 | +3.75 GB (+8.3%) | +18.75 GB (+41.7%) | 38 → 17 | 54 → 40 | 75 → 60 |
| **FP8 / INT8 (8-bit)** | 18.20 | 24.61 | 45.02 | +3.75 GB (+16.0%) | +18.75 GB (+80.1%) | 54 → 27 | 76 → 56 | 83 → 75 |
| **INT4 / AWQ / GPTQ / Q4** | 10.34 | 16.89 | 33.60 | +3.75 GB (+29.4%) | +18.75 GB (+147.0%) | **76 → 36** | **85 → 61** | **90 → 85** |

---

## 3. Direct Answers to Context-Length VRAM Scaling Questions

### How much extra VRAM does moving from 8K to 32K or 128K context require?
**Direct answer:** Across all 100 open-weight models with FP16 KV cache (concurrency=1), increasing context from **8K to 32K** adds a median of **+3.75 GB** (`+29.4%` in INT4, `+16.0%` in FP8, `+8.3%` in FP16), while scaling from **8K to 128K** adds a median of **+18.75 GB** (`+147.0%` in INT4, `+80.1%` in FP8, `+41.7%` in FP16). Because KV cache scales linearly with context length independent of weight quantization, smaller INT4 models experience the largest relative VRAM jump (`+243.8%` median for `≤8B` models at 128K).

### How severely does 128K context reduce single-GPU model compatibility?
**Direct answer:** In INT4 (concurrency=1), a **24 GB GPU** ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) drops from **76 / 100** models at 8K to **61** at 32K and **36** at 128K—losing **40 models** (mostly in the `9B–35B` tier, which falls from `47 → 11`). A **48 GB GPU** ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) drops from **85 → 61**, while an **80 GB GPU** ([A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) retains **85 / 100** models even at 128K context.

---

## 4. Related CloudGPU Resources

- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
