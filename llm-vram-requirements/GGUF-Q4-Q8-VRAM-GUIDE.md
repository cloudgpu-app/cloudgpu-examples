# GGUF Q4 vs Q8 vs FP16 LLM VRAM Guide for Ollama & llama.cpp (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Quantization VRAM Guide](./QUANTIZATION-VRAM-GUIDE.md) | [vLLM / Ollama / SGLang Sizing](./VLLM-OLLAMA-SGLANG-SIZING.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). In **Ollama** and **llama.cpp**, **Q4** (4-bit GGUF, e.g. `Q4_K_M`) cuts weight VRAM by ~75% vs FP16, while **Q8** (8-bit GGUF, `Q8_0`) cuts weight VRAM by ~50% with near-FP16 fidelity. All numbers below come directly from our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`, single-user, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. Q4 vs Q8 vs FP16 VRAM Requirements (8K & 32K Context)

| Model | Q4 (4-bit) 8K (GB) | Q4 (4-bit) 32K (GB) | Q8 (8-bit) 8K (GB) | Q8 (8-bit) 32K (GB) | FP16 8K (GB) | Recommended 1× GPU (Q4 / Q8) | Dedicated VRAM Page |
|---|---|---|---|---|---|---|---|
| **Llama 3.1 8B** | **6.22** | **9.22** | 10.43 | 13.43 | 18.86 | 24GB ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-8B** | **6.43** | **9.80** | 10.73 | 14.11 | 19.34 | 24GB ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [qwen3-8b](https://cloudgpu.app/vram/qwen3-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | **10.02** | **13.77** | 17.79 | 21.54 | 33.33 | 24GB ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** | **19.26** | **30.88** | 33.64 | 45.27 | 62.41 | 24GB (Q4 8K) / 32GB (Q4 32K) / 48GB (Q8) | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | **20.22** | **26.22** | 37.44 | 43.44 | 71.88 | 24GB (Q4 8K) / 32GB (Q4 32K) / 48GB (Q8) | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** | **40.56** | **48.06** | 77.63 | 85.13 | 151.76 | 48GB ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4), Q4 8K) / 80GB ([H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4), Q8 8K) | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. Ollama & llama.cpp Practical Sizing Notes

- **Watch `num_ctx` in Ollama:** Raising context from 8K to 32K adds **+11.62 GB** on **Gemma 3 27B** (`19.26 → 30.88 GB` in Q4) and **+6.00 GB** on **Qwen3-32B** (`20.22 → 26.22 GB` in Q4), pushing both from 24GB ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) into 32GB ([RTX 5090](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)).
- **Enable KV cache quantization for tight fits:** Setting `OLLAMA_KV_CACHE_TYPE=q8_0` (or `-ctk q8_0 -ctv q8_0` in `llama-server`) cuts KV cache VRAM in half, keeping **Llama 3.3 70B Q4 at 32K** comfortably under **48 GB ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4))**.

---

## 3. Check Any Model & Deploy

- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
