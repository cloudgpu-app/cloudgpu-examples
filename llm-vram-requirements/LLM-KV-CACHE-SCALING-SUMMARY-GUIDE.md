# Open-Weight LLM KV Cache Scaling Summary Guide (GQA vs MLA, 8K to 128K Context)

We are the CloudGPU team. This direct-answer reference summarizes how **FP16 KV cache VRAM scales from 8K to 32K and 128K context** across **100 open-weight LLMs** (93 GQA models and 7 MLA models) under **FP16/BF16**, **FP8/INT8**, and **INT4/Q4** weight quantization, derived directly from our public dataset (`open_llm_vram_dataset.csv` and `open_llm_vram_kv_cache_scaling_summary.csv`, v2.32.0, updated 2026-12-20).

- **Structured Data**: [open_llm_vram_kv_cache_scaling_summary.csv](./open_llm_vram_kv_cache_scaling_summary.csv) | [open_llm_vram_kv_cache_scaling_summary.jsonl](./open_llm_vram_kv_cache_scaling_summary.jsonl)
- **Interactive Calculator**: [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator)
- **Live GPU Pricing & Deployment**: [CloudGPU Pricing](https://cloudgpu.app/pricing) | [Deploy GPU](https://cloudgpu.app/deploy) (per-minute billing, 1-minute minimum, billing stops when destroyed; single deposit ≥ $100 gets $10 bonus, ≥ $500 gets $60 bonus, higher tier applies)

---

## Key Direct Answers (At a Glance)

1. **At 128K context in INT4/Q4, KV cache exceeds model weights in 76 of 100 open-weight LLMs.**
   - Across all 100 models (concurrency = 1, FP16 KV cache), median KV cache grows **16x** from **1.25 GB** (8K) to **5.00 GB** (32K) to **20.00 GB** (128K).
   - In INT4/Q4, median KV cache share of total VRAM rises from **9.8%** at 8K to **30.3%** at 32K and **63.5%** at 128K (up to **94.1%**).
2. **GQA (93 models) vs MLA (7 models) at 128K context:**
   - **GQA (93 models)**: Median KV cache is **20.00 GB** (range **1.50 GB – 100.00 GB**). In INT4/Q4, KV cache exceeds model weights in **76 of 93 GQA models (81.7%)**; in FP8/INT8, **45 of 93**; in FP16/BF16, **25 of 93**.
   - **MLA (7 models)**: Median KV cache is **8.58 GB** (range **3.80 GB – 8.58 GB**). Even at 128K context in INT4/Q4, median KV cache is only **2.4%** of total VRAM (max **29.1%**), and **0 of 7** MLA models have KV cache exceed model weights.
3. **Why weight quantization alone does not prevent long-context OOM:**
   - Quantizing weights from FP16 to INT4 cuts weight VRAM by ~4x, but **leaves FP16 KV cache unchanged** (median **20.00 GB** at 128K). To reduce KV cache at long context or high concurrency, enable FP8 KV cache quantization or allocate multi-GPU VRAM.

---

## Summary Table: All 100 Open-Weight LLMs (Concurrency = 1, FP16 KV Cache)

| Precision | Context | Models | Min KV (GB) | Median KV (GB) | Max KV (GB) | Median KV % of Total | Max KV % of Total | Models Where KV > Weights | Median Total VRAM (GB) | Most Common GPU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| FP16 / BF16 (16-bit) | 8,192 | 100 | 0.09 | 1.25 | 6.25 | 2.8% | 28.0% | 0 | 34.66 | RTX 3090 |
| FP16 / BF16 (16-bit) | 32,768 | 100 | 0.38 | 5.00 | 25.00 | 10.3% | 60.8% | 5 | 38.37 | RTX 3090 |
| FP16 / BF16 (16-bit) | 131,072 | 100 | 1.50 | 20.00 | 100.00 | 31.4% | 86.1% | 25 | 64.56 | 2x RTX 3090 |
| FP8 / INT8 (8-bit) | 8,192 | 100 | 0.09 | 1.25 | 6.25 | 5.3% | 37.5% | 1 | 18.20 | RTX 3090 |
| FP8 / INT8 (8-bit) | 32,768 | 100 | 0.38 | 5.00 | 25.00 | 18.4% | 70.6% | 11 | 24.61 | RTX 3090 |
| FP8 / INT8 (8-bit) | 131,072 | 100 | 1.50 | 20.00 | 100.00 | 47.4% | 90.6% | 45 | 45.02 | 2x RTX 3090 |
| INT4 / AWQ / GPTQ / Q4 (4-bit) | 8,192 | 100 | 0.09 | 1.25 | 6.25 | 9.8% | 50.0% | 5 | 10.34 | RTX 3090 |
| INT4 / AWQ / GPTQ / Q4 (4-bit) | 32,768 | 100 | 0.38 | 5.00 | 25.00 | 30.3% | 80.0% | 25 | 16.89 | RTX 3090 |
| INT4 / AWQ / GPTQ / Q4 (4-bit) | 131,072 | 100 | 1.50 | 20.00 | 100.00 | 63.5% | 94.1% | 76 | 33.60 | RTX 3090 |

---

## GQA vs MLA Breakdown (INT4/Q4 & FP16/BF16)

| Attention Type | Precision | Context | Models | Min KV (GB) | Median KV (GB) | Max KV (GB) | Median KV % of Total | Models Where KV > Weights | Median Total VRAM (GB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GQA** | FP16 / BF16 (16-bit) | 8,192 | 93 | 0.09 | 1.25 | 6.25 | 2.8% | 0 | 33.52 |
| **GQA** | FP16 / BF16 (16-bit) | 32,768 | 93 | 0.38 | 5.00 | 25.00 | 10.4% | 5 | 38.08 |
| **GQA** | FP16 / BF16 (16-bit) | 131,072 | 93 | 1.50 | 20.00 | 100.00 | 31.8% | 25 | 56.98 |
| **GQA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 8,192 | 93 | 0.09 | 1.25 | 6.25 | 9.9% | 5 | 10.27 |
| **GQA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 32,768 | 93 | 0.38 | 5.00 | 25.00 | 30.5% | 25 | 15.00 |
| **GQA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 131,072 | 93 | 1.50 | 20.00 | 100.00 | 63.7% | 76 | 33.33 |
| **MLA** | FP16 / BF16 (16-bit) | 8,192 | 7 | 0.24 | 0.54 | 0.54 | 0.0% | 0 | 1,410.64 |
| **MLA** | FP16 / BF16 (16-bit) | 32,768 | 7 | 0.95 | 2.14 | 2.14 | 0.2% | 0 | 1,412.24 |
| **MLA** | FP16 / BF16 (16-bit) | 131,072 | 7 | 3.80 | 8.58 | 8.58 | 0.6% | 0 | 1,418.68 |
| **MLA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 8,192 | 7 | 0.24 | 0.54 | 0.54 | 0.2% | 0 | 353.81 |
| **MLA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 32,768 | 7 | 0.95 | 2.14 | 2.14 | 0.6% | 0 | 355.42 |
| **MLA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 131,072 | 7 | 3.80 | 8.58 | 8.58 | 2.4% | 0 | 361.85 |

---

## Formula & Methodology

All VRAM figures use the unified CloudGPU formula verified against `config.json` parameters:

$$\text{Total VRAM} = \text{Weights} + \text{KV Cache} + 1.0\text{ GB} + 0.05 \times \text{Weights}$$

- **GQA KV Cache (FP16)**: $2 \times \text{num\_hidden\_layers} \times \text{num\_key\_value\_heads} \times \text{head\_dim} \times \text{context\_length} \times 2\text{ bytes} \div 1024^3$
- **MLA KV Cache (FP16)**: $\text{num\_hidden\_layers} \times (\text{kv\_lora\_rank} + \text{qk\_rope\_head\_dim}) \times \text{context\_length} \times 2\text{ bytes} \div 1024^3$

For custom context lengths, FP8 KV cache, or multi-user concurrency, use the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator) or inspect [open_llm_vram_concurrency_fp8kv.csv](./open_llm_vram_concurrency_fp8kv.csv). Check live GPU availability and per-minute rates at [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing).
