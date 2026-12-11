# Maximum Context Length & Concurrency by GPU Tier (v1.6.0)

[Back to Dataset README](./README.md) | [Multi-GPU Guide](./MULTI-GPU-GUIDE.md) | [vLLM / Ollama / SGLang Sizing](./VLLM-OLLAMA-SGLANG-SIZING.md) | [Quantization VRAM Guide](./QUANTIZATION-VRAM-GUIDE.md)

Maintained by the **CloudGPU team** (`https://cloudgpu.app`). All numbers below come directly from [`open_llm_vram_max_context_by_gpu.csv`](./open_llm_vram_max_context_by_gpu.csv) (also in `.jsonl` and `.parquet`), computed with the same open formula as the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`../hf-vram-calculator-space/vram_calc.py`):

- **Base VRAM** = `weights_gb + overhead_gb`, where `weights_gb = params_b × bits / 8` and `overhead_gb = 1.0 + 0.05 × weights_gb`.
- **Remaining KV Budget** = `gpu_vram_gb − base_vram_gb`.
- **Max Total KV Tokens** (context length × concurrent sequences) = `floor((remaining_gb × 1024³) / kv_bytes_per_token)`.

---

## Single-GPU Maximum Context Tokens (FP16 KV Cache vs FP8 KV Cache)

> Values show the **total KV cache token budget** (context × concurrency) that fits on one GPU after weights and runtime overhead. `0` means the model weights + overhead alone exceed that GPU's VRAM.

| Model | Precision | Base VRAM (GB) | 24 GB (RTX 4090) FP16 KV | 32 GB (RTX 5090) FP16 KV | 48 GB (L40S) FP16 KV / FP8 KV | 80 GB (H100 / A100) FP16 KV / FP8 KV | 141 GB (H200) FP16 KV | 192 GB (B200) FP16 KV | VRAM Page |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Llama 3.3 70B Instruct | INT4 (4-bit) | 38.06 | 0 | 0 | 32,571 / 65,142 | 137,428 / 274,857 | 337,313 | 504,430 | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Llama 3.3 70B Instruct | FP8/INT8 (8-bit) | 75.13 | 0 | 0 | 0 / 0 | 15,958 / 31,916 | 215,842 | 382,959 | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Qwen3-32B | INT4 (4-bit) | 18.22 | 23,674 | 56,442 | 121,978 / 243,957 | 253,050 / 506,101 | 502,906 | 711,802 | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Qwen3-32B | FP8/INT8 (8-bit) | 35.44 | 0 | 0 | 51,445 / 102,891 | 182,517 / 365,035 | 432,373 | 641,269 | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Qwen3-32B | FP16/BF16 (16-bit) | 69.88 | 0 | 0 | 0 / 0 | 41,451 / 82,903 | 291,307 | 500,203 | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Gemma 3 27B IT | INT4 (4-bit) | 15.39 | 18,202 | 35,114 | 68,939 / 137,879 | 136,589 / 273,179 | 265,547 | 373,364 | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Mistral Small 3.1 24B | INT4 (4-bit) | 13.60 | 68,157 | 120,586 | 225,443 / 450,887 | 435,159 / 870,318 | 834,928 | 1,169,162 | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Llama 3.1 8B Instruct | FP16/BF16 (16-bit) | 17.86 | 50,298 | 115,834 | 246,906 / 493,813 | 509,050 / 1,018,101 | 1,008,762 | 1,426,554 | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| gpt-oss-120b (MoE) | INT4 (4-bit) | 62.32 | 0 | 0 | 0 / 0 | 257,483 / 514,967 | 1,145,860 | 1,888,601 | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| gpt-oss-120b (MoE) | FP8/INT8 (8-bit) | 123.64 | 0 | 0 | 0 / 0 | 0 / 0 | 252,823 | 995,564 | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## Direct Answers to Common Long-Context & Concurrency Questions

### 1. What is the maximum context length for Llama 3.3 70B on a single 48 GB L40S vs an 80 GB H100?
- **On a single 48 GB [L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) (INT4):** Base VRAM is **38.06 GB** (`35.30 GB` weights + `2.76 GB` overhead), leaving `9.94 GB` for KV cache. At `327,680` bytes/token (FP16 KV), the maximum total KV budget is **32,571 tokens** (just shy of a single 32,768-token prompt). Enabling **FP8 KV cache** doubles capacity to **65,142 tokens** (two 32K concurrent requests).
- **On a single 80 GB [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) or [A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) (INT4):** Remaining VRAM is `41.94 GB`, supporting up to **137,428 tokens** at FP16 KV (a full 128K single-user context) or **274,857 tokens** at FP8 KV (up to 8 concurrent 32K requests).
- **In FP8/INT8 weights:** Base VRAM is **75.13 GB**, so a single 80 GB GPU only has **15,958 tokens** of FP16 KV headroom (or **31,916 tokens** with FP8 KV). For long-context 8-bit Llama 3.3 70B, move to a single 141 GB [H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) (**215,842 tokens** FP16 KV) or 2× 80 GB GPUs.

### 2. Can Qwen3-32B (INT4) run 32K context on a 24 GB RTX 4090?
- **Not with FP16 KV cache:** Qwen3-32B INT4 uses **18.22 GB** base VRAM, leaving `5.78 GB` on a 24 GB [RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4). At `262,144` bytes/token (FP16 KV), that caps out at **23,674 tokens**.
- **Two ways to fit 32K+ context:** Enable **FP8 KV cache** on the 24 GB card (**47,349 tokens** max), or step up to a 32 GB [RTX 5090](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) (**56,442 tokens** at FP16 KV) or 48 GB [L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) (**121,978 tokens** at FP16 KV).

### 3. How many concurrent 32K requests can gpt-oss-120b (INT4) serve on one 80 GB H100 vs one 141 GB H200?
- Because `gpt-oss-120b` uses compact KV cache (`73,728` bytes/token at FP16 KV) and `62.32 GB` base VRAM in INT4:
  - **1× 80 GB H100:** **257,483 tokens** at FP16 KV (~7 concurrent 32K requests) or **514,967 tokens** at FP8 KV (~15 concurrent 32K requests).
  - **1× 141 GB H200:** **1,145,860 tokens** at FP16 KV (~34 concurrent 32K requests).
  - **1× 192 GB [B200](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4):** **1,888,601 tokens** at FP16 KV (~57 concurrent 32K requests).

---

## Live Calculator, Pricing & GPU Availability

- **Interactive VRAM Calculator:** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)
