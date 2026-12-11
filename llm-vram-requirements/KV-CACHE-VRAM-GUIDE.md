# KV Cache VRAM Guide: GQA vs MLA & FP8 KV Cache Savings (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [vLLM / Ollama / SGLang Sizing](./VLLM-OLLAMA-SGLANG-SIZING.md) | [Max Context by GPU](./MAX-CONTEXT-BY-GPU.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). When serving open-weight LLMs at long context lengths (32K–128K tokens) or multiple concurrent users, **KV cache**—not model weights—often becomes the primary GPU VRAM bottleneck.

All numbers in this guide come directly from our reproducible **100-model open-weight dataset** (`open_llm_vram_concurrency_fp8kv.csv` and `model_architecture_index.csv`), calculated with the exact formulas used by the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) and official Hugging Face `config.json` architecture fields.

---

## 1. How KV Cache VRAM Is Calculated (GQA vs MLA)

In our 100-model architecture index (`model_architecture_index.csv`), **93 models use Grouped-Query Attention (GQA)** and **7 models use Multi-head Latent Attention (MLA)** (DeepSeek-R1, DeepSeek-R1-0528, DeepSeek-V3, DeepSeek-V3.1, Kimi K2, DeepSeek-V2-Lite, DeepSeek-Coder-V2-Lite).

- **GQA (Grouped-Query Attention):**
  `KV Cache (bytes) = 2 × num_hidden_layers × num_key_value_heads × head_dim × context_length × concurrency × kv_bytes_per_element`
- **MLA (Multi-head Latent Attention):**
  `KV Cache (bytes) = num_hidden_layers × (kv_lora_rank + qk_rope_head_dim) × context_length × concurrency × kv_bytes_per_element`
- **KV Cache Precision (`kv_bytes_per_element`):**
  - `FP16 / BF16 KV`: **2 bytes** per element
  - `FP8 KV` (`--kv-cache-dtype fp8` in vLLM / SGLang): **1 byte** per element — cuts KV cache VRAM by **50%**

Total VRAM in this dataset follows our consistent calculator formula:
`Total VRAM = Model Weights + KV Cache + Overhead (1 GB + 5% of Weights)`

---

## 2. FP16 KV vs FP8 KV Comparison (INT4 Weights, Concurrency = 4)

The table below compares **4 concurrent users** running **INT4 (4-bit)** weights at **32K** and **128K** context lengths across 10 high-demand open-weight models:

| Model | KV Arch | Context | Weights (GB) | FP16 KV (GB) | FP8 KV (GB) | FP8 Savings (GB) | Total VRAM (FP16 KV) | Total VRAM (FP8 KV) | Dedicated VRAM Page |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Gemma 3 27B IT** | GQA (62L, 16 KVH) | 32K | 13.70 | 62.00 | 31.00 | **31.00** | 77.39 GB | **46.39 GB** | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Gemma 3 27B IT** | GQA (62L, 16 KVH) | 128K | 13.70 | 248.00 | 124.00 | **124.00** | 263.38 GB | **139.38 GB** | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Llama 3.3 70B Instruct** | GQA (80L, 8 KVH) | 32K | 35.30 | 40.00 | 20.00 | **20.00** | 78.06 GB | **58.06 GB** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Llama 3.3 70B Instruct** | GQA (80L, 8 KVH) | 128K | 35.30 | 160.00 | 80.00 | **80.00** | 198.06 GB | **118.06 GB** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen3-32B** | GQA (64L, 8 KVH) | 32K | 16.40 | 32.00 | 16.00 | **16.00** | 50.22 GB | **34.22 GB** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | GQA (64L, 8 KVH) | 128K | 16.40 | 128.00 | 64.00 | **64.00** | 146.22 GB | **82.22 GB** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-235B-A22B (MoE)** | GQA (94L, 4 KVH) | 32K | 117.50 | 23.50 | 11.75 | **11.75** | 147.88 GB | **136.12 GB** | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Qwen3-235B-A22B (MoE)** | GQA (94L, 4 KVH) | 128K | 117.50 | 94.00 | 47.00 | **47.00** | 218.38 GB | **171.38 GB** | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Mistral Small 3.1 24B** | GQA (40L, 8 KVH) | 32K | 12.00 | 20.00 | 10.00 | **10.00** | 33.60 GB | **23.60 GB** | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Mistral Small 3.1 24B** | GQA (40L, 8 KVH) | 128K | 12.00 | 80.00 | 40.00 | **40.00** | 93.60 GB | **53.60 GB** | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Llama 3.1 8B Instruct** | GQA (32L, 8 KVH) | 32K | 4.01 | 16.00 | 8.00 | **8.00** | 21.22 GB | **13.22 GB** | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Llama 3.1 8B Instruct** | GQA (32L, 8 KVH) | 128K | 4.01 | 64.00 | 32.00 | **32.00** | 69.22 GB | **37.22 GB** | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen3-30B-A3B (MoE)** | GQA (48L, 4 KVH) | 32K | 15.25 | 12.00 | 6.00 | **6.00** | 29.01 GB | **23.01 GB** | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **Qwen3-30B-A3B (MoE)** | GQA (48L, 4 KVH) | 128K | 15.25 | 48.00 | 24.00 | **24.00** | 65.01 GB | **41.01 GB** | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **GPT-OSS-120B (MoE)** | GQA (36L, 8 KVH, hd=64) | 32K | 58.40 | 9.00 | 4.50 | **4.50** | 71.32 GB | **66.82 GB** | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **GPT-OSS-120B (MoE)** | GQA (36L, 8 KVH, hd=64) | 128K | 58.40 | 36.00 | 18.00 | **18.00** | 98.32 GB | **80.32 GB** | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **DeepSeek-R1 (671B MoE)** | MLA (61L, 512+64) | 32K | 335.50 | 8.58 | 4.29 | **4.29** | 361.85 GB | **357.56 GB** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | MLA (61L, 512+64) | 128K | 335.50 | 34.31 | 17.16 | **17.15** | 387.59 GB | **370.43 GB** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Kimi K2 (1T MoE)** | MLA (61L, 512+64) | 128K | 500.00 | 34.31 | 17.16 | **17.15** | 560.31 GB | **543.16 GB** | [/vram/kimi-k2](https://cloudgpu.app/vram/kimi-k2) |

---

## 3. Direct Answers to Common KV Cache Questions

### Why does DeepSeek-R1 (671B) use less KV cache than Llama 3.3 70B?
**Direct answer:** DeepSeek-R1 uses **Multi-head Latent Attention (MLA)**, which compresses the KV cache into a low-rank latent vector (`kv_lora_rank = 512`, `qk_rope_head_dim = 64` across 61 layers). At **128K context and concurrency = 4**, DeepSeek-R1's FP16 KV cache is only **34.31 GB** (or **17.16 GB** with FP8 KV). By contrast, Llama 3.3 70B uses **GQA** (`80 layers × 8 KV heads × 128 head_dim`), which requires **160.00 GB** of FP16 KV cache (or **80.00 GB** with FP8 KV) under the same workload—nearly **4.7× more KV cache** despite having ~9.5× fewer total parameters.

### When does enabling FP8 KV cache drop you to a smaller GPU tier?
**Direct answer:** FP8 KV cache delivers the largest hardware tier reductions on high-KV-head GQA models at 32K–128K context:
- **Mistral Small 3.1 24B (INT4, 32K, concurrency = 4):** Drops from **33.60 GB** (FP16 KV) to **23.60 GB** (FP8 KV), fitting on a single **24 GB GPU** ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)).
- **Qwen3-30B-A3B (INT4, 32K, concurrency = 4):** Drops from **29.01 GB** (FP16 KV) to **23.01 GB** (FP8 KV), fitting on a single **24 GB GPU**.
- **Gemma 3 27B IT (INT4, 32K, concurrency = 4):** Drops from **77.39 GB** (requires an 80 GB GPU) to **46.39 GB** (fits on a single **48 GB GPU** such as [L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)).
- **Llama 3.3 70B (INT4, 128K, concurrency = 4):** Drops from **198.06 GB** to **118.06 GB**, fitting on a single **141 GB [H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** instead of multi-GPU.

### How can I query FP8 KV savings for all 100 models locally?
**Direct answer:** Use the bundled `query_examples.py` script in this repository:
```bash
python3 query_examples.py --model gemma-3-27b --max-context
```
Or open the interactive [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) to adjust precision, context length, and concurrency in real time.

---

## 4. Related CloudGPU Resources

- **Interactive VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU Rental for LLM Inference & vLLM:** [LLM Inference](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [vLLM Hosting](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Single-GPU Tiers:** [RTX 4090 (24 GB)](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [L40S (48 GB)](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [H100 (80 GB)](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [H200 (141 GB)](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
