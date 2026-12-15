# Single 80GB GPU LLM Guide: A100 80GB vs H100 80GB VRAM & Model Capacity (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [H100 vs H200 vs B200 Guide](./DATACENTER-GPU-H100-H200-B200-GUIDE.md) | [Single-GPU Tier Selection](./GPU-TIER-SELECTION-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). Both the **NVIDIA A100 80GB** and **NVIDIA H100 80GB** provide **80 GB of HBM VRAM**, so they share identical single-GPU model capacity limits. The key practical difference is precision support: **H100 80GB** includes native **FP8 Tensor Cores** (ideal for FP8 weights and FP8 KV cache in vLLM/SGLang), whereas **A100 80GB** is commonly paired with **INT4 (AWQ/GPTQ/GGUF)** or **BF16/FP16**.

All numbers below come directly from our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`, single-user, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. How Many of the 100 Open-Weight LLMs Fit on 1× 80GB GPU?

| Precision | 8K Context (≤ 80 GB) | 32K Context (≤ 80 GB) | 128K Context (≤ 80 GB) | Typical GPU Choice |
|---|---|---|---|---|
| **INT4 / AWQ / GPTQ (4-bit)** | **90 / 100** | **89 / 100** | **85 / 100** | [A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) or [H100 80GB](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **FP8 / INT8 (8-bit)** | **83 / 100** | **77 / 100** | **75 / 100** | [H100 80GB](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) (native FP8) |
| **FP16 / BF16 (16-bit)** | **75 / 100** | **73 / 100** | **60 / 100** | [A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) or [H100 80GB](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. Representative 27B–141B Models on a Single 80GB GPU

| Model | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP16 8K (GB) | Single 80GB Fit Summary | Dedicated VRAM Page |
|---|---|---|---|---|---|---|---|
| **Gemma 3 27B IT** | **19.26** | **30.88** | **33.64** | **45.27** | **62.41** | Fits FP16 8K, FP8 32K, INT4 32K | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | **20.22** | **26.22** | **37.44** | **43.44** | **71.88** | Fits FP16 8K, FP8 32K, INT4 32K | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x7B (46.7B MoE)** | **26.52** | **29.52** | **51.04** | **54.04** | 100.07 | Fits FP8 32K & INT4 32K | [mixtral-8x7b](https://cloudgpu.app/vram/mixtral-8x7b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B Instruct** | **40.56** | **48.06** | **77.63** | 85.13 | 151.76 | Fits FP8 8K & INT4 32K (FP8 32K needs 141GB H200 or 2× 80GB) | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B-Instruct** | **41.67** | **49.17** | **79.84** | 87.34 | 156.17 | Fits FP8 8K (tight) & INT4 32K | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Llama-70B** | **40.56** | **48.06** | **77.63** | 85.13 | 151.76 | Fits FP8 8K & INT4 32K | [deepseek-r1-distill-llama-70b](https://cloudgpu.app/vram/deepseek-r1-distill-llama-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Scout (17B×16E MoE)** | **59.73** | **64.22** | 116.95 | 121.45 | 231.40 | Fits INT4 8K & INT4 32K | [llama-4-scout](https://cloudgpu.app/vram/llama-4-scout?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Large 123B (2411)** | **68.33** | **76.58** | 132.90 | 141.15 | 262.05 | Fits INT4 8K & INT4 32K | [mistral-large-123b](https://cloudgpu.app/vram/mistral-large-123b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x22B (141B MoE)** | **76.78** | 82.03 | 150.80 | 156.05 | 298.85 | Fits INT4 8K (32K needs 141GB H200 or 2× 80GB) | [mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. Deployment & Calculator Links

- **Rent A100 80GB:** [https://cloudgpu.app/rent-a100-80gb](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Rent H100 80GB:** [https://cloudgpu.app/rent-h100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
