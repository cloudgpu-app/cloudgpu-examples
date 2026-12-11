# vLLM, Ollama, and SGLang VRAM Sizing & OOM Troubleshooting Guide

Maintained by the **CloudGPU team** ([https://cloudgpu.app](https://cloudgpu.app)). All baseline VRAM numbers below come directly from the **CloudGPU Open-Weight LLM VRAM Requirements Dataset (`v1.5.0`)**—[`open_llm_vram_dataset.csv`](./open_llm_vram_dataset.csv) and [`open_llm_vram_concurrency_fp8kv.csv`](./open_llm_vram_concurrency_fp8kv.csv)—using the same formula as the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4):

- **Weights (GB)** = `params_b × bits_per_param ÷ 8`
- **KV Cache (GB)** = architecture-specific GQA / MHA / MLA formula from official Hugging Face `config.json`
- **Runtime Overhead (GB)** = `1.0 GB + 5% × Weights`

---

## How vLLM, SGLang, and Ollama Allocate VRAM Differently

Even with the exact same model weights and context length, inference engines reserve GPU memory differently at startup:

| Inference Engine | Default VRAM Behavior | Key Memory Control Flags | Typical Headroom Practice |
|---|---|---|---|
| **vLLM** | Pre-allocates a fixed fraction of total GPU VRAM for the PagedAttention KV cache pool (default `0.90`). | `--gpu-memory-utilization`, `--max-model-len`, `--max-num-seqs`, `--kv-cache-dtype fp8`, `--enforce-eager` | Lower `--gpu-memory-utilization` to `0.85` if sharing a GPU or hitting CUDA graph OOM; cap `--max-model-len` to your real workload. |
| **SGLang** | Reserves a static fraction of free VRAM for RadixAttention KV cache (default `~0.88–0.90` depending on GPU). | `--mem-fraction-static`, `--context-length`, `--kv-cache-dtype fp8_e5m2`, `--disable-cuda-graph` | Lower `--mem-fraction-static` to `0.80–0.85` when enabling long contexts or high concurrency. |
| **Ollama (llama.cpp)** | Allocates weights + KV cache dynamically based on `num_ctx` (often defaults to `2048` or `4096` unless overridden) and `OLLAMA_NUM_PARALLEL`. | `OLLAMA_MAX_LOADED_MODELS`, `OLLAMA_NUM_PARALLEL`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0` | Watch out for silent CPU offloading when `num_ctx` is raised to `32K` or `128K` on 24 GB / 48 GB GPUs. |

---

## Reference VRAM Budgets by Model, Context, and Concurrency (`v1.5.0`)

### 1. Single-User Baseline (`concurrency = 1`, FP16 KV Cache)

| Model | Precision | 8K Total (GB) | 32K Total (GB) | 128K Total (GB) | Dedicated VRAM Page |
|---|---|---:|---:|---:|---|
| **Llama 3.1 8B** | FP16 / BF16 | **18.86** | **21.86** | **33.86** | [cloudgpu.app/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Llama 3.1 8B** | INT4 / Q4 | **6.22** | **9.22** | **21.22** | [cloudgpu.app/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen3-14B** | FP8 / INT8 | **17.79** | **21.54** | **36.54** | [cloudgpu.app/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Qwen3-14B** | INT4 / Q4 | **10.02** | **13.77** | **28.77** | [cloudgpu.app/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Qwen3-32B** | FP16 / BF16 | **71.88** | **77.88** | **101.88** | [cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | FP8 / INT8 | **37.44** | **43.44** | **67.44** | [cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | INT4 / Q4 | **20.22** | **26.22** | **50.22** | [cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Llama 3.3 70B** | FP8 / INT8 | **77.63** | **85.13** | **115.13** | [cloudgpu.app/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Llama 3.3 70B** | INT4 / Q4 | **40.56** | **48.06** | **78.06** | [cloudgpu.app/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **DeepSeek-R1 (671B MoE)** | FP8 / INT8 | **706.09** | **707.69** | **714.13** | [cloudgpu.app/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | INT4 / Q4 | **353.81** | **355.42** | **361.85** | [cloudgpu.app/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |

### 2. Multi-User Concurrency (`concurrency = 4`): FP16 KV Cache vs FP8 KV Cache

When serving 4 concurrent requests in vLLM or SGLang, KV cache becomes the dominant memory term at 32K–128K context. Switching KV cache from FP16 to FP8 cuts KV cache VRAM in half:

| Model (INT4 / Q4 Weights) | Context | Concurrency | FP16 KV Cache (GB) | Total w/ FP16 KV (GB) | FP8 KV Cache (GB) | Total w/ FP8 KV (GB) | VRAM Saved (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3-32B** | 32K | 4 | 32.00 | **50.22** | 16.00 | **34.22** | **16.00** |
| **Qwen3-32B** | 128K | 4 | 128.00 | **146.22** | 64.00 | **82.22** | **64.00** |
| **Llama 3.3 70B** | 32K | 4 | 40.00 | **78.06** | 20.00 | **58.06** | **20.00** |
| **Llama 3.3 70B** | 128K | 4 | 160.00 | **198.06** | 80.00 | **118.06** | **80.00** |

---

## Direct Answers: Common OOM Scenarios & Fixes

### Why does vLLM OOM on a 24 GB GPU with Qwen3-32B INT4?
- At **8K context**, **Qwen3-32B INT4** needs **20.22 GB** (`16.40 GB` weights + `2.00 GB` KV cache + `1.82 GB` overhead), which fits on a 24 GB GPU (such as RTX 4090).
- However, if vLLM reads the model's native `max_position_embeddings` (32K+) without `--max-model-len 8192`, the 32K baseline jumps to **26.22 GB**—exceeding 24 GB before the first request arrives.
- **Fix:** Pass `--max-model-len 8192 --gpu-memory-utilization 0.88` on 24 GB GPUs, or move to a 32 GB (RTX 5090) / 48 GB (L40S) GPU for 32K context.

### Why does Llama 3.3 70B INT4 fit on 1× L40S (48 GB) at 8K but fail at 32K?
- At **8K context (concurrency = 1)**, **Llama 3.3 70B INT4** requires **40.56 GB** (`35.30 GB` weights + `2.50 GB` KV cache + `2.76 GB` overhead), leaving ~7.44 GB of headroom on a 48 GB GPU.
- At **32K context**, KV cache grows 4× to `10.00 GB`, pushing total VRAM to **48.06 GB**—just over 48 GB.
- **Fix:** Either cap `--max-model-len 16384`, enable FP8 KV cache (`--kv-cache-dtype fp8` in vLLM / `OLLAMA_KV_CACHE_TYPE=q8_0` in Ollama), or step up to an **80 GB GPU** (A100 80GB / H100) or **2× RTX 5090 (64 GB)**.

### Why does Ollama suddenly slow down when I raise `num_ctx` to 32K?
- Unlike vLLM (which fails fast with CUDA OOM), Ollama silently offloads layers to system RAM/CPU when total VRAM exceeds the GPU's capacity.
- For example, **Qwen3-14B INT4** uses **13.77 GB** at 32K context (fits on 24 GB), but **28.77 GB** at 128K context (overflows 24 GB and spills to CPU).
- **Fix:** Enable Flash Attention and quantized KV cache (`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`), or verify your exact context budget in the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4).

---

## Deploy vLLM or Ollama on CloudGPU

CloudGPU offers **per-minute billing (1-minute minimum, billing stops when destroyed)**. Check live GPU availability on [/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) and current rates on [/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4):

- [Rent GPU for vLLM](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [vLLM Template](https://cloudgpu.app/templates/vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- [Ollama Template](https://cloudgpu.app/templates/ollama?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [Rent GPU for LLM Inference](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
