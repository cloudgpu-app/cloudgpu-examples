# Open-Weight LLM VRAM Component Breakdown Summary: Weights vs KV Cache vs Overhead (100 Models, 2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Context Growth Summary (8K→128K)](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.md) | [128K Long-Context Summary](./LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). Where does GPU VRAM actually go when serving an open-weight LLM—**model weights, KV cache, or runtime overhead**? Using our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`), we generated a 9-row derived component breakdown table ([`open_llm_vram_component_breakdown_summary.csv`](./open_llm_vram_component_breakdown_summary.csv) / [`.jsonl`](./open_llm_vram_component_breakdown_summary.jsonl)) across **8K, 32K, and 128K** context lengths × **FP16, FP8, and INT4** weights (`concurrency=1`, FP16 KV cache, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. Median VRAM Component Breakdown Across 100 Open-Weight LLMs (Concurrency = 1)

| Context | Precision | Median Total VRAM (GB) | Median Weights (GB) | Median Weights Share (%) | Median KV Cache (GB) | Median KV Share (%) | Median Overhead (GB) | Median Overhead Share (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **8K** | **FP16** | 34.66 | 31.40 | **89.3%** | 1.25 | 2.8% | 2.57 | 7.4% |
| **8K** | **FP8** | 18.20 | 15.70 | **84.0%** | 1.25 | 5.3% | 1.79 | 9.6% |
| **8K** | **INT4** | 10.34 | 7.85 | **75.0%** | 1.25 | 9.8% | 1.39 | 12.9% |
| **32K** | **FP16** | 38.37 | 31.40 | **82.6%** | 5.00 | 10.3% | 2.57 | 6.2% |
| **32K** | **FP8** | 24.61 | 15.70 | **72.9%** | 5.00 | 18.4% | 1.79 | 7.1% |
| **32K** | **INT4** | 16.89 | 7.85 | **59.0%** | 5.00 | **30.3%** | 1.39 | 8.8% |
| **128K** | **FP16** | 64.56 | 31.40 | **64.2%** | 20.00 | **31.4%** | 2.57 | 4.8% |
| **128K** | **FP8** | 45.02 | 15.70 | **48.4%** | 20.00 | **47.4%** | 1.79 | 4.8% |
| **128K** | **INT4** | 33.60 | 7.85 | **32.5%** | 20.00 | **63.5%** | 1.39 | 4.8% |

---

## 2. Direct Answers to LLM Memory Composition Questions

### What percentage of LLM VRAM is model weights vs KV cache?
**Direct answer:** At **8K context** (`concurrency=1`), **model weights** dominate VRAM across all precisions (**89.3%** median share in FP16, **84.0%** in FP8, **75.0%** in INT4), while FP16 KV cache stays under **10%** (`2.8%–9.8%`). At **128K context**, the balance flips for quantized models: in **FP8**, weights (**48.4%**) and KV cache (**47.4%**) split VRAM nearly evenly; in **INT4**, **KV cache (63.5%)** becomes nearly double the **model weights (32.5%)**.

### How much runtime overhead should I budget on top of weights and KV cache?
**Direct answer:** Using the CloudGPU calculator formula (`Overhead = 1.0 GB + 5% × Weights`), median runtime overhead is **1.39 GB** in INT4, **1.79 GB** in FP8, and **2.57 GB** in FP16—representing **12.9%** of total VRAM for short-context INT4 models at 8K, tapering down to **4.8%** at 128K context as KV cache grows.

---

## 3. Related CloudGPU Resources

- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU Rental for LLM Inference & vLLM:** [LLM Inference](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [vLLM Hosting](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
