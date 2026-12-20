# Open-Weight LLM FP8 KV Cache Savings Summary Guide (Concurrency = 4, 32K & 128K Context)

We are the **CloudGPU team**. This direct-answer reference quantifies how much total GPU VRAM is saved—and how often you can step down to a smaller GPU tier—when switching from **FP16 KV cache to FP8 KV cache** at **concurrency = 4** across **100 open-weight LLMs** (93 GQA models and 7 MLA models), derived directly from our public dataset (`open_llm_vram_concurrency_fp8kv.csv` and `open_llm_vram_fp8_kv_savings_summary.csv`, v2.33.0, updated 2026-12-20).

- **Structured Data**: [open_llm_vram_fp8_kv_savings_summary.csv](./open_llm_vram_fp8_kv_savings_summary.csv) | [open_llm_vram_fp8_kv_savings_summary.jsonl](./open_llm_vram_fp8_kv_savings_summary.jsonl)
- **Interactive Calculator**: [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator)
- **Live GPU Pricing & Deployment**: [CloudGPU Pricing](https://cloudgpu.app/pricing) | [Deploy GPU](https://cloudgpu.app/deploy) (per-minute billing, 1-minute minimum, billing stops when destroyed; single deposit ≥ $100 gets $10 bonus, ≥ $500 gets $60 bonus, higher tier applies)

---

## Key Direct Answers (At a Glance)

1. **At 128K context (concurrency = 4, INT4/Q4), FP8 KV cache downgrades the required GPU tier for 78 of 100 models (78.0%).**
   - Median total VRAM drops from **95.75 GB** to **55.86 GB**, saving a median **40.00 GB** (**43.7%**, up to **200.00 GB / 49.2%**).
2. **At 32K context (concurrency = 4, INT4/Q4), FP8 KV cache downgrades the GPU tier for 39 of 100 models (39.0%).**
   - Median total VRAM drops from **33.60 GB** to **23.01 GB** (crossing below the 24 GB single-GPU threshold), saving a median **10.00 GB** (**31.7%**, up to **50.00 GB / 47.1%**).
3. **GQA (93 models) vs MLA (7 models) under FP8 KV cache:**
   - **GQA (93 models)**: At 128K + INT4/Q4, FP8 KV cache saves a median **40.00 GB (43.8%)** and downgrades **72 of 93 models (77.4%)**.
   - **MLA (7 models)**: Because MLA already compresses KV cache, 32K FP8 KV savings are **4.29 GB** (0 downgrades). At 128K + INT4/Q4, FP8 KV saves **17.16 GB (4.4%)**, which is still enough to downgrade **6 of 7 models (85.7%)** across cluster boundaries.

---

## Summary Table: All 100 Open-Weight LLMs (Concurrency = 4)

| Precision | Context | Models | Median VRAM FP16 KV (GB) | Median VRAM FP8 KV (GB) | Median Saved (GB) | Max Saved (GB) | Median Saved % | Max Saved % | GPU Tier Downgrades |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 / BF16 (16-bit) | 32,768 | 100 | 64.56 | 48.22 | 10.00 | 50.00 | 15.7% | 43.1% | 33 / 100 (33.0%) |
| FP16 / BF16 (16-bit) | 131,072 | 100 | 131.40 | 89.05 | 40.00 | 200.00 | 32.3% | 48.1% | 59 / 100 (59.0%) |
| FP8 / INT8 (8-bit) | 32,768 | 100 | 45.02 | 32.77 | 10.00 | 50.00 | 23.7% | 45.3% | 23 / 100 (23.0%) |
| FP8 / INT8 (8-bit) | 131,072 | 100 | 110.72 | 66.20 | 40.00 | 200.00 | 39.2% | 48.7% | 64 / 100 (64.0%) |
| INT4 / AWQ / GPTQ / Q4 (4-bit) | 32,768 | 100 | 33.60 | 23.01 | 10.00 | 50.00 | 31.7% | 47.1% | 39 / 100 (39.0%) |
| INT4 / AWQ / GPTQ / Q4 (4-bit) | 131,072 | 100 | 95.75 | 55.86 | 40.00 | 200.00 | 43.7% | 49.2% | 78 / 100 (78.0%) |

---

## GQA vs MLA Breakdown (Concurrency = 4)

| Architecture | Precision | Context | Models | Median FP16 KV (GB) | Median FP8 KV (GB) | Median Saved (GB) | Median Saved % | GPU Tier Downgrades |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GQA** | FP16 / BF16 (16-bit) | 32,768 | 93 | 56.98 | 44.37 | 10.00 | 15.9% | 33 / 93 (35.5%) |
| **GQA** | FP16 / BF16 (16-bit) | 131,072 | 93 | 130.32 | 83.45 | 40.00 | 32.6% | 57 / 93 (61.3%) |
| **GQA** | FP8 / INT8 (8-bit) | 32,768 | 93 | 42.23 | 28.99 | 10.00 | 23.9% | 23 / 93 (24.7%) |
| **GQA** | FP8 / INT8 (8-bit) | 131,072 | 93 | 106.20 | 65.66 | 40.00 | 39.3% | 64 / 93 (68.8%) |
| **GQA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 32,768 | 93 | 33.33 | 21.61 | 10.00 | 31.9% | 39 / 93 (41.9%) |
| **GQA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 131,072 | 93 | 93.60 | 53.60 | 40.00 | 43.8% | 72 / 93 (77.4%) |
| **MLA** | FP16 / BF16 (16-bit) | 32,768 | 7 | 1,418.68 | 1,414.39 | 4.29 | 0.3% | 0 / 7 (0.0%) |
| **MLA** | FP16 / BF16 (16-bit) | 131,072 | 7 | 1,444.41 | 1,427.26 | 17.15 | 1.2% | 2 / 7 (28.6%) |
| **MLA** | FP8 / INT8 (8-bit) | 32,768 | 7 | 714.13 | 709.84 | 4.29 | 0.6% | 0 / 7 (0.0%) |
| **MLA** | FP8 / INT8 (8-bit) | 131,072 | 7 | 739.86 | 722.71 | 17.15 | 2.3% | 0 / 7 (0.0%) |
| **MLA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 32,768 | 7 | 361.85 | 357.56 | 4.29 | 1.2% | 0 / 7 (0.0%) |
| **MLA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 131,072 | 7 | 387.59 | 370.43 | 17.16 | 4.4% | 6 / 7 (85.7%) |

---

## Formula & Tools

$$\text{Total VRAM} = \text{Weights} + \text{KV Cache} + 1.0\text{ GB} + 0.05 \times \text{Weights}$$

Model your own concurrency and FP8 KV cache settings interactively at [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator), and check live GPU pricing and availability at [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing) and [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy).
