# Open-Weight LLM Quantization VRAM Guide (FP16 vs INT8 vs INT4)

**Maintained by the CloudGPU team** (`https://cloudgpu.app`).

This guide summarizes how weight quantization (**FP16/BF16 16-bit** vs **FP8/INT8 8-bit** vs **INT4/AWQ/GPTQ/Q4 4-bit**) reduces GPU VRAM requirements and shifts GPU tier eligibility across the **100 open-weight LLMs** in the [CloudGPU Open-Weight LLM VRAM Requirements Dataset](./README.md) (`v1.5.0`, `open_llm_vram_dataset.csv`).

- **Interactive VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU Comparison (RTX 4090 vs 5090 vs A100):** [https://cloudgpu.app/compare/rtx-4090-vs-5090-vs-a100](https://cloudgpu.app/compare/rtx-4090-vs-5090-vs-a100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **LLM Inference GPUs:** [https://cloudgpu.app/rent-gpu-for-llm-inference](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 1. Formula: Why INT4 Does Not Cut Total VRAM by 75%

All numbers in this guide use the exact formula from [`vram_calc.py`](../hf-vram-calculator-space/vram_calc.py) and `https://cloudgpu.app/gpu-vram-calculator`:

$$\text{Total VRAM (GB)} = \underbrace{\frac{\text{Params} \times \text{Bits}}{8}}_{\text{Weights}} + \text{KV Cache} + \underbrace{1.0 + 0.05 \times \text{Weights}}_{\text{Runtime Overhead}}$$

- **Weights** scale linearly with bit width (INT8 = 50% of FP16; INT4 = 25% of FP16).
- **KV Cache** is **unchanged** by weight-only quantization (it depends on model architecture, context length, concurrency, and KV precision).
- **Runtime Overhead** (`1.0 GB + 5% × weights`) shrinks with weights, but keeps a 1.0 GB floor.

Because KV cache stays fixed under weight-only quantization, models with large KV caches (or long contexts like 32K/128K) see smaller total VRAM savings than 75% when moving from FP16 to INT4.

---

## 2. How Many of the 100 Models Fit in 24 GB / 48 GB / 80 GB? (32K Context, Concurrency = 1)

| Precision | Fits ≤ 24 GB ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | Fits ≤ 48 GB ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | Fits ≤ 80 GB ([A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
|---|---:|---:|---:|
| **FP16 / BF16 (16-bit)** | 35 / 100 | 52 / 100 | 73 / 100 |
| **FP8 / INT8 (8-bit)** | 49 / 100 (+14) | 75 / 100 (+23) | 77 / 100 (+4) |
| **INT4 / AWQ / GPTQ / Q4 (4-bit)** | 61 / 100 (+26 vs FP16) | 77 / 100 (+25 vs FP16) | 89 / 100 (+16 vs FP16) |

---

## 3. FP16 vs INT8 vs INT4 Comparison for Popular Open-Weight LLMs (32K Context, Concurrency = 1)

| Model | Params | FP16 / BF16 Total VRAM | FP8 / INT8 Total VRAM | INT4 / AWQ / Q4 Total VRAM | KV Cache (32K) | VRAM Saved (FP16 → INT4) | Model VRAM Page |
|---|---:|---:|---:|---:|---:|---:|---|
| **DeepSeek-R1** | 671.0B | 1,412.24 GB | 707.69 GB | 355.42 GB | 2.14 GB | 1,056.82 GB (74.8%) | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 405B Instruct** | 405.0B | 867.25 GB | 442.00 GB | 229.38 GB | 15.75 GB | 637.87 GB (73.6%) | [/vram/llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | 235.0B | 500.38 GB | 253.62 GB | 130.25 GB | 5.88 GB | 370.13 GB (74.0%) | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **GPT-OSS-120B (MoE)** | 116.8B | 248.53 GB | 125.89 GB | 64.57 GB | 2.25 GB | 183.96 GB (74.0%) | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B Instruct** | 70.6B | 159.26 GB | 85.13 GB | 48.06 GB | 10.00 GB | 111.20 GB (69.8%) | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | 32.8B | 77.88 GB | 43.44 GB | 26.22 GB | 8.00 GB | 51.66 GB (66.3%) | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B IT** | 27.4B | 74.04 GB | 45.27 GB | 30.88 GB | 15.50 GB | 43.16 GB (58.3%) | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Small 3.1 24B** | 24.0B | 56.40 GB | 31.20 GB | 18.60 GB | 5.00 GB | 37.80 GB (67.0%) | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | 14.8B | 37.08 GB | 21.54 GB | 13.77 GB | 5.00 GB | 23.31 GB (62.9%) | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 8B Instruct** | 8.03B | 21.86 GB | 13.43 GB | 9.22 GB | 4.00 GB | 12.64 GB (57.8%) | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 4. Direct Answers to Common Quantization VRAM Questions

### Q1: Can Llama 3.3 70B INT4 run on a single 48 GB GPU?
**At 8K context: yes (40.56 GB). At 32K context: it exceeds 48 GB by 0.06 GB (48.06 GB).**
- **8K context breakdown:** 35.30 GB weights + 2.50 GB KV cache + 2.76 GB overhead = **40.56 GB** → fits on 1× 48 GB [L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) with 7.44 GB headroom.
- **32K context breakdown:** 35.30 GB weights + 10.00 GB KV cache + 2.76 GB overhead = **48.06 GB** → requires either FP8 KV cache, a slightly lower context cap, 1× 80 GB [A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4), or 2× 48 GB GPUs.
- Details: [Llama 3.3 70B VRAM Page](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### Q2: Can Qwen3-32B INT4 or Gemma 3 27B INT4 fit on a single 24 GB RTX 4090?
**At 8K context: yes for both. At 32K context: neither fits on 24 GB—both need a 32 GB RTX 5090 or 48 GB L40S.**
- **Qwen3-32B INT4:** **20.22 GB** at 8K context (16.40 GB weights + 2.00 GB KV cache + 1.82 GB overhead, fits 1× 24 GB [RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) vs **26.22 GB** at 32K context (fits 1× 32 GB [RTX 5090](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) or 48 GB [L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)).
- **Gemma 3 27B IT INT4:** **19.26 GB** at 8K context (13.70 GB weights + 3.88 GB KV cache + 1.69 GB overhead, fits 1× 24 GB RTX 4090) vs **30.88 GB** at 32K context (13.70 GB weights + 15.50 GB KV cache + 1.69 GB overhead → fits 1× 32 GB RTX 5090 or 48 GB L40S).

### Q3: Which 100B+ open-weight model fits on a single 80 GB GPU with INT4 quantization?
**GPT-OSS-120B (116.8B MoE) needs 64.57 GB at 32K context in INT4**, fitting comfortably on a single 80 GB [A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) or [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) with 15.43 GB headroom (58.40 GB weights + 2.25 GB KV cache + 3.92 GB overhead). In FP16, the same model requires **248.53 GB** (multi-GPU).
- Details: [GPT-OSS-120B VRAM Page](https://cloudgpu.app/vram/gpt-oss-120b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

---

*Data source: `open_llm_vram_dataset.csv` (v1.5.0, updated 2026-12-11), maintained by the CloudGPU team. For custom context lengths, batch sizes, or KV cache precisions, use [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4). Live GPU availability is shown at [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) and per-minute billing details at [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4).*
