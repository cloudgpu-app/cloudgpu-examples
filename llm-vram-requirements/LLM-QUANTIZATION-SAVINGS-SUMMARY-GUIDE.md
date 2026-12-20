# LLM Quantization VRAM Savings Summary (FP16 → FP8 & INT4 Across 100 Open-Weight Models, 2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Quantization VRAM Guide](./QUANTIZATION-VRAM-GUIDE.md) | [Single-GPU Max Context Summary](./LLM-MAX-CONTEXT-SUMMARY-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). How much GPU VRAM does weight quantization actually save once **KV cache** and **runtime overhead** are included? Using our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`), we generated a 30-row derived summary table ([`open_llm_vram_quantization_savings_summary.csv`](./open_llm_vram_quantization_savings_summary.csv) / [`.jsonl`](./open_llm_vram_quantization_savings_summary.jsonl)) measuring exact **FP16 → FP8 (8-bit)** and **FP16 → INT4 (4-bit)** total VRAM reductions across **8K, 32K, and 128K** context lengths (`Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`, single-user, FP16 KV cache).

---

## 1. Overall 100-Model Quantization Savings (8K / 32K / 128K Context)

| Context | Transition | Median FP16 VRAM (GB) | Median Target VRAM (GB) | Median Saved (GB) | Mean VRAM Saved (%) | Fits 24 GB (FP16 → Target) | Fits 48 GB (FP16 → Target) | Fits 80 GB (FP16 → Target) |
|---|---|---:|---:|---:|---:|---|---|---|
| **8K** | **FP16 → FP8** | 34.66 | 18.20 | 16.49 | **45.16%** | 38 → **54** | 54 → **76** | 75 → **83** |
| **8K** | **FP16 → INT4** | 34.66 | 10.34 | 24.73 | **67.73%** | 38 → **76** | 54 → **85** | 75 → **90** |
| **32K** | **FP16 → FP8** | 38.37 | 24.61 | 16.49 | **40.81%** | 35 → **49** | 52 → **75** | 73 → **77** |
| **32K** | **FP16 → INT4** | 38.37 | 16.89 | 24.73 | **61.22%** | 35 → **61** | 52 → **77** | 73 → **89** |
| **128K** | **FP16 → FP8** | 64.56 | 45.02 | 16.49 | **31.53%** | 17 → **27** | 40 → **56** | 60 → **75** |
| **128K** | **FP16 → INT4** | 64.56 | 33.60 | 24.73 | **47.29%** | 17 → **36** | 40 → **61** | 60 → **85** |

---

## 2. Quantization Savings by Parameter Tier (32K Context)

| Parameter Tier | Models | Transition | Median FP16 (GB) | Median Target (GB) | Median Saved (GB) | Mean Saved (%) | Fits 24 GB | Fits 48 GB | Fits 80 GB |
|---|---:|---|---:|---:|---:|---:|---|---|---|
| **Small (1B–10B)** | 37 | FP16 → FP8 | 18.71 | 10.73 | 7.67 | 33.71% | 35 → 36 | 37 → 37 | 37 → 37 |
| **Small (1B–10B)** | 37 | FP16 → INT4 | 18.71 | 7.02 | 11.50 | 50.57% | 35 → **37** | 37 → 37 | 37 → 37 |
| **Mid (11B–35B)** | 38 | FP16 → FP8 | 56.40 | 31.20 | 25.20 | 42.81% | 0 → 13 | 15 → **38** | 36 → 38 |
| **Mid (11B–35B)** | 38 | FP16 → INT4 | 56.40 | 19.01 | 37.80 | 64.22% | 0 → **24** | 15 → **38** | 36 → 38 |
| **Large (36B–80B)** | 10 | FP16 → FP8 | 159.26 | 85.13 | 74.13 | 46.78% | 0 → 0 | 0 → 0 | 0 → 2 |
| **Large (36B–80B)** | 10 | FP16 → INT4 | 159.26 | 48.06 | 111.20 | 70.17% | 0 → 0 | 0 → 2 | 0 → **10** |
| **Frontier (81B+)** | 15 | FP16 → FP8 | 847.00 | 427.00 | 420.00 | 49.27% | 0 → 0 | 0 → 0 | 0 → 0 |
| **Frontier (81B+)** | 15 | FP16 → INT4 | 847.00 | 217.00 | 630.00 | 73.90% | 0 → 0 | 0 → 0 | 0 → 4 |

---

## 3. Direct Answers to Common Quantization Questions

### Does INT4 quantization really cut total LLM VRAM by 75%?
**Direct answer:** Only for model weights, not total VRAM. Across our 100-model dataset, **FP16 → INT4** reduces total VRAM by an average of **67.73%** at 8K context, **61.22%** at 32K context, and **47.29%** at 128K context—because the FP16 KV cache and fixed 1 GB runtime overhead do not shrink when only weights are quantized.

### Which model size benefits most from FP8 or INT4 on a single GPU?
**Direct answer:** **11B–35B models** (38 models in our dataset). At 32K context, **0 of 38** fit on a 24 GB GPU in FP16, whereas **13** fit in FP8 and **24** fit in INT4; on a 48 GB GPU ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)), **all 38** fit once quantized to FP8 or INT4. Similarly, **all 10** models in the **36B–80B** tier fit on a single **80 GB GPU** ([A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) at 32K in INT4 (vs **0 of 10** in FP16).

---

## 4. Related CloudGPU Resources

- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU Rental Pages:** [RTX 4090 (24 GB)](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S (48 GB)](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 80GB](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
