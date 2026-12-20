# Single-GPU Max Context Capacity Summary Guide (24GB to 192GB VRAM, FP16 vs FP8 KV Cache)

We are the **CloudGPU team**. This direct-answer reference summarizes how many of the **100 open-weight LLMs** in our public dataset can run at **8K, 32K, 128K, and 256K context** on a **single GPU** across 6 VRAM tiers (**24GB, 32GB, 48GB, 80GB, 141GB, 192GB**), comparing **FP16 KV cache** vs **FP8 KV cache** (`open_llm_vram_max_context_by_gpu.csv` and `open_llm_vram_max_context_summary.csv`, v2.34.0, updated 2026-12-20).

- **Structured Data**: [open_llm_vram_max_context_summary.csv](./open_llm_vram_max_context_summary.csv) | [open_llm_vram_max_context_summary.jsonl](./open_llm_vram_max_context_summary.jsonl)
- **Interactive Calculator**: [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator)
- **Live GPU Pricing & Deployment**: [CloudGPU Pricing](https://cloudgpu.app/pricing) | [Deploy GPU](https://cloudgpu.app/deploy) (per-minute billing, 1-minute minimum, billing stops when destroyed; single deposit ≥ $100 gets $10 bonus, ≥ $500 gets $60 bonus, higher tier applies)

---

## Key Direct Answers (At a Glance)

1. **Single 24GB GPU (RTX 3090 / RTX 4090) in INT4/Q4:**
   - Fits **76 / 100 models** at 8K context, **61 / 100** at 32K (FP16 KV), and **36 / 100** at 128K (FP16 KV).
   - Enabling **FP8 KV cache** boosts 128K capacity on a single 24GB GPU from **36 → 56 models (+20 models)** and 256K capacity from **18 → 36 models (2×)**.
2. **Single 32GB GPU (RTX 5090) vs 48GB GPU (RTX 4090 48GB / L40S) in INT4/Q4:**
   - **32GB**: Fits **77** models at 8K, **76** at 32K (FP16 KV), and **45** at 128K (**62** with FP8 KV).
   - **48GB**: Fits **85** models at 8K, **77** at 32K (FP16 KV; **85** with FP8 KV), and **61** at 128K (**76** with FP8 KV).
3. **Single 80GB (A100/H100), 141GB (H200), and 192GB (B200) GPUs:**
   - **80GB INT4/Q4**: Fits **90** models at 8K and **85** at 128K (**88** with FP8 KV).
   - **141GB INT4/Q4**: Fits **91** models at 8K and **90** at 128K (**91** with FP8 KV).
   - **192GB INT4/Q4**: Fits **92** models at 8K and **91** at 128K; even in **FP16/BF16**, a single 192GB GPU fits **85** models at 8K and **82** at 128K (**85** with FP8 KV).

---

## INT4 / Q4 Single-GPU Max Context Summary (100 Open-Weight LLMs)

| GPU VRAM | Example GPUs | KV Cache | Fit 8K | Fit 32K | Fit 128K | Fit 256K | Median Max Tokens (Fitting Models) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **24 GB** | RTX 3090 / RTX 4090 | FP16 KV | 76 | 61 | 36 | 18 | 118,013 |
| **24 GB** | RTX 3090 / RTX 4090 | FP8 KV | 76 | 75 | 56 | 36 | 236,027 |
| **32 GB** | RTX 5090 | FP16 KV | 77 | 76 | 45 | 25 | 167,706 |
| **32 GB** | RTX 5090 | FP8 KV | 77 | 77 | 62 | 45 | 335,413 |
| **48 GB** | RTX 4090 48GB / L40S | FP16 KV | 85 | 77 | 61 | 43 | 265,355 |
| **48 GB** | RTX 4090 48GB / L40S | FP8 KV | 85 | 85 | 76 | 61 | 530,710 |
| **80 GB** | A100 80GB / H100 80GB | FP16 KV | 90 | 89 | 85 | 62 | 456,556 |
| **80 GB** | A100 80GB / H100 80GB | FP8 KV | 90 | 90 | 88 | 85 | 913,112 |
| **141 GB** | H200 141GB | FP16 KV | 91 | 91 | 90 | 88 | 874,840 |
| **141 GB** | H200 141GB | FP8 KV | 91 | 91 | 91 | 90 | 1,749,680 |
| **192 GB** | B200 192GB | FP16 KV | 92 | 91 | 91 | 90 | 1,204,944 |
| **192 GB** | B200 192GB | FP8 KV | 92 | 91 | 91 | 91 | 2,409,889 |

---

## FP8 / INT8 & FP16 / BF16 Single-GPU 128K Context Capacity (FP16 KV → FP8 KV)

| GPU VRAM | FP8 Weights (Fit 8K) | FP8 Weights (Fit 128K: FP16→FP8 KV) | FP16 Weights (Fit 8K) | FP16 Weights (Fit 128K: FP16→FP8 KV) |
| :--- | ---: | ---: | ---: | ---: |
| **24 GB** | 54 | 27 → 39 | 38 | 17 → 25 |
| **32 GB** | 59 | 39 → 50 | 42 | 26 → 34 |
| **48 GB** | 76 | 56 → 61 | 54 | 40 → 49 |
| **80 GB** | 83 | 75 → 77 | 75 | 60 → 62 |
| **141 GB** | 89 | 88 → 88 | 77 | 77 → 77 |
| **192 GB** | 90 | 90 → 90 | 85 | 82 → 85 |

---

## Formula & Tools

$$\text{Total VRAM} = \text{Weights} + \text{KV Cache} + 1.0\text{ GB} + 0.05 \times \text{Weights}$$

Calculate exact max context length for any model and GPU at [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator), and check live GPU pricing and availability at [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing) and [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy).
