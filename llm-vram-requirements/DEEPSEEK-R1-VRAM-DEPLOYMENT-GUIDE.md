# DeepSeek-R1 Full Family VRAM & GPU Deployment Guide (1.5B–671B, 2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Reasoning LLM VRAM Guide](./REASONING-LLM-VRAM-GUIDE.md) | [Flagship VRAM Comparison](./FLAGSHIP-LLM-VRAM-COMPARISON.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). The **DeepSeek-R1** family spans from **1.5B** to **671B MoE** (`DeepSeek-R1` and `DeepSeek-R1-0528`). Because the 671B flagship uses **Multi-head Latent Attention (MLA)**, its 32K KV cache adds only ~1.6 GB over 8K, while the dense Distill variants (7B–70B) use GQA and run on a single consumer or data-center GPU.

All numbers below come directly from our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`, single-user, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. DeepSeek-R1 & Distill Series VRAM Matrix (8K & 32K Context)

| Model | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP16 8K (GB) | Recommended GPU Configuration | Dedicated VRAM Page |
|---|---|---|---|---|---|---|---|
| **DeepSeek-R1-Distill-Qwen-1.5B** | **2.01** | **2.66** | 2.79 | 3.45 | 4.37 | 1× 24GB ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [deepseek-r1-distill-qwen-1-5b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-1-5b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-7B** | **5.43** | **6.74** | 9.42 | 10.73 | 17.40 | 1× 24GB ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [deepseek-r1-distill-qwen-7b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-7b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Llama-8B** | **6.20** | **9.20** | 10.40 | 13.40 | 18.80 | 1× 24GB ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [deepseek-r1-distill-llama-8b](https://cloudgpu.app/vram/deepseek-r1-distill-llama-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-14B** | **10.27** | **14.77** | 18.04 | 22.54 | 33.58 | 1× 24GB ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [deepseek-r1-distill-qwen-14b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-32B** | **20.22** | **26.22** | 37.44 | 43.44 | 71.88 | 1× 32GB ([RTX 5090](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 1× 48GB ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Llama-70B** | **40.56** | **48.06** | 77.63 | 85.13 | 151.76 | 1× 48GB ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4 8K) / 1× 80GB ([H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8 8K) | [deepseek-r1-distill-llama-70b](https://cloudgpu.app/vram/deepseek-r1-distill-llama-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 / R1-0528 (671B MoE)** | **353.81** | **355.42** | **706.09** | **707.69** | 1410.64 | 8× 80GB ([H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 8× 141GB ([H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) / 4× 192GB ([B200](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. Deployment & Calculator Links

- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
