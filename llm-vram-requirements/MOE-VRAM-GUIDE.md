# MoE Model VRAM Requirements & the Active Parameters Myth

[Back to Dataset README](./README.md) | [Multi-GPU Guide](./MULTI-GPU-GUIDE.md) | [Quantization VRAM Guide](./QUANTIZATION-VRAM-GUIDE.md) | [Max Context by GPU](./MAX-CONTEXT-BY-GPU.md) | [Interactive VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

We are the **CloudGPU team** (`https://cloudgpu.app`). One of the most common sizing mistakes when deploying Mixture-of-Experts (MoE) LLMs is calculating GPU VRAM from **active parameters** instead of **total parameters**.

**Direct rule:** **Active parameters control inference compute (FLOPs / token generation speed), but total parameters control GPU VRAM.** Because the router can dispatch any token to any expert layer, **all expert weights must remain resident in GPU VRAM** unless you explicitly offload experts to CPU RAM (at a major throughput penalty).

All numbers below are computed directly from the **CloudGPU Open-Weight LLM VRAM Requirements Dataset (v1.6.0+)** using official Hugging Face `config.json` metadata and the same formula as [cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4):
- **Weights** = `total_params_b × bits_per_param ÷ 8`
- **KV Cache** = Architecture-specific GQA / MLA formula at **32K context (`32768` tokens), concurrency = 1, FP16 KV**
- **Runtime Overhead** = `1.0 GB + 5% × Weights`

---

## Flagship MoE Models: Total vs. Active Parameters & 32K Context VRAM

| Model | Total Params | KV Type | FP16 / BF16 (GB) | FP8 / INT8 (GB) | INT4 / Q4 (GB) | Entry GPU Fit (INT4 @ 32K) | Dedicated VRAM Page |
|---|---:|---|---:|---:|---:|---|---|
| **Kimi K2 (1T MoE)** | 1000.0B | MLA | 2,103.14 | 1,053.14 | **528.14** | 4× B200 (768 GB) / 8× H100 (640 GB) | [cloudgpu.app/vram/kimi-k2](https://cloudgpu.app/vram/kimi-k2?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MoE)** | 671.0B | MLA | 1,412.24 | 707.69 | **355.42** | 2× B200 (384 GB) / 8× RTX 4090 48GB (384 GB) | [cloudgpu.app/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Maverick (17B×128E)** | 400.0B | GQA | 847.00 | 427.00 | **217.00** | 2× H200 (282 GB) / 4× H100 (320 GB) | [cloudgpu.app/vram/llama-4-maverick](https://cloudgpu.app/vram/llama-4-maverick?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **GLM-4.5 (355B MoE)** | 355.0B | GQA | 758.00 | 385.25 | **198.88** | 2× H200 (282 GB) / 4× H100 (320 GB) | [cloudgpu.app/vram/glm-4-5](https://cloudgpu.app/vram/glm-4-5?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | 235.0B | GQA | 500.38 | 253.62 | **130.25** | 1× H200 (141 GB) / 2× H100 (160 GB) | [cloudgpu.app/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x22B Instruct** | 141.0B | GQA | 304.10 | 156.05 | **82.03** | 1× H200 (141 GB) / 2× L40S (96 GB) | [cloudgpu.app/vram/mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **GPT-OSS-120B (MoE)** | 116.8B | GQA | 248.53 | 125.89 | **64.57** | 1× A100 80GB / 1× H100 (80 GB) | [cloudgpu.app/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Scout (17B×16E)** | 109.0B | GQA | 235.90 | 121.45 | **64.22** | 1× A100 80GB / 1× H100 (80 GB) | [cloudgpu.app/vram/llama-4-scout](https://cloudgpu.app/vram/llama-4-scout?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **GLM-4.5-Air (106B MoE)** | 106.0B | GQA | 229.35 | 118.05 | **62.40** | 1× A100 80GB / 1× H100 (80 GB) | [cloudgpu.app/vram/glm-4-5-air](https://cloudgpu.app/vram/glm-4-5-air?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x7B Instruct** | 46.7B | GQA | 103.07 | 54.04 | **29.52** | 1× RTX 5090 (32 GB) / 1× L40S (48 GB) | [cloudgpu.app/vram/mixtral-8x7b](https://cloudgpu.app/vram/mixtral-8x7b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-30B-A3B (MoE)** | 30.5B | GQA | 68.05 | 36.02 | **20.01** | 1× RTX 4090 (24 GB) / 1× RTX 3090 (24 GB) | [cloudgpu.app/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **gpt-oss-20b (MoE)** | 21.0B | GQA | 46.60 | 24.55 | **13.53** | 1× RTX 4090 (24 GB) / 1× RTX 3090 (24 GB) | [cloudgpu.app/vram/gpt-oss-20b](https://cloudgpu.app/vram/gpt-oss-20b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## Frequently Asked Questions (Direct Answers)

### Why does Qwen3-30B-A3B need 20.01 GB VRAM in INT4 if only 3B parameters are active?
Because **all 30.5B total parameters** must be loaded into GPU memory for full-speed inference:
- **INT4 / Q4 (4-bit) at 32K context:** `15.25 GB` weights (`30.5B × 4 ÷ 8`) + `3.00 GB` KV cache + `1.76 GB` runtime overhead = **20.01 GB** total VRAM.
- That fits comfortably on a single **24 GB GPU** ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) or [RTX 3090](https://cloudgpu.app/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)), whereas **FP8 / INT8** requires **36.02 GB** (1× [L40S 48GB](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)) and **FP16 / BF16** requires **68.05 GB** (1× [A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) or [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)).
- Full breakdown: [cloudgpu.app/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### Can Qwen3-235B-A22B run on a single GPU?
**Yes, in INT4 on a single 141 GB H200 (or 192 GB B200),** even though it has 235B total parameters:
- **INT4 / Q4 (4-bit) at 32K context:** `117.50 GB` weights + `5.88 GB` KV cache + `6.88 GB` overhead = **130.25 GB** total VRAM — fits on **1× [H200 (141 GB)](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** or **2× [H100 (80 GB)](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)**.
- **FP8 / INT8 (8-bit) at 32K context:** **253.62 GB** total VRAM — fits on **2× H200 (282 GB)** or **4× H100 (320 GB)**.
- Full breakdown: [cloudgpu.app/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### Why is DeepSeek-R1's KV cache only 2.14 GB at 32K context?
DeepSeek-R1 (`671B` total MoE parameters) uses **Multi-Head Latent Attention (MLA)**, which compresses the KV cache into a low-rank latent vector. At **32K context (concurrency = 1, FP16 KV)**:
- **KV cache is only `2.14 GB`** — smaller than many 32B GQA models.
- However, weights still dominate: **335.50 GB** in INT4 (**355.42 GB** total), **671.00 GB** in FP8 (**707.69 GB** total), and **1,342.00 GB** in FP16 (**1,412.24 GB** total).
- Full breakdown: [cloudgpu.app/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4).

---

## Deploying MoE Models on CloudGPU

CloudGPU offers **per-minute billing (1-minute minimum, billing stops when destroyed)** across single-GPU and multi-GPU instances:
- **Interactive Calculator:** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **LLM Inference GPUs:** [https://cloudgpu.app/rent-gpu-for-llm-inference](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing:** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)
