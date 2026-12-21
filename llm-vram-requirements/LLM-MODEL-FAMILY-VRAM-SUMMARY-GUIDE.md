# Open-Weight LLM VRAM Summary by Model Family (100 Models, 32K Context, 2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [VRAM by Parameter Size](./LLM-PARAM-TIER-VRAM-SUMMARY-GUIDE.md) | [Dense vs MoE Summary](./LLM-ARCHITECTURE-VRAM-SUMMARY-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). How much GPU VRAM does each major open-weight model family require at **32K context**? From our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`), we generated a 30-row derived model-family summary table ([`open_llm_vram_model_family_summary.csv`](./open_llm_vram_model_family_summary.csv) / [`.jsonl`](./open_llm_vram_model_family_summary.jsonl)) covering **Qwen (24), DeepSeek (12), Llama (11), Mistral / Mixtral (11), Gemma (7), Phi (6), GLM (4), GPT-OSS (2), Kimi (1), and Other Open-Weight (22)** across FP16, FP8, and INT4 (`Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`, concurrency=1, FP16 KV cache).

---

## 1. INT4 / Q4 VRAM Range & Single-GPU Fit by Model Family (32K Context)

| Model Family | Models | Min VRAM (GB) | Median VRAM (GB) | Max VRAM (GB) | Fits 24 GB | Fits 48 GB | Fits 80 GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen** | 24 | 1.63 | 14.73 | 260.75 | **15** | **20** | **22** |
| **DeepSeek** | 12 | 2.66 | 20.49 | 355.42 | **6** | **7** | **8** |
| **Llama** | 11 | 2.65 | 48.06 | 229.38 | **4** | **5** | **9** |
| **Mistral / Mixtral** | 11 | 8.81 | 18.60 | 82.03 | **8** | **9** | **10** |
| **Gemma** | 7 | 2.34 | 16.33 | 30.88 | **5** | **7** | **7** |
| **Phi** | 6 | 7.02 | 14.96 | 27.00 | **5** | **6** | **6** |
| **GLM** | 4 | 7.19 | 41.05 | 198.88 | **2** | **2** | **3** |
| **GPT-OSS** | 2 | 13.53 | 39.05 | 64.57 | **1** | **1** | **2** |
| **Kimi** | 1 | 528.14 | 528.14 | 528.14 | 0 | 0 | 0 |
| **Other Open-Weight** | 22 | 4.83 | 10.86 | 51.95 | **15** | **20** | **22** |

---

## 2. Direct Answers to Model-Family VRAM Questions

### Which open-weight model families fit 100% on a single 48GB or 80GB GPU in INT4 at 32K?
**Direct answer:** At 32K context in INT4, **all 7 Gemma models** (max `30.88 GB`) and **all 6 Phi models** (max `27.00 GB`) fit on a single **48 GB GPU** ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)). On a single **80 GB GPU** ([A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)), **both GPT-OSS models** (20B & 120B, max `64.57 GB`) and **all 22 Other Open-Weight models** (max `51.95 GB`) also fit 100%.

### Which families offer the widest selection for a single 24GB GPU (RTX 4090 / RTX 3090)?
**Direct answer:** **Qwen** (`15 / 24` models fit 24 GB at 32K INT4), **Other Open-Weight** (`15 / 22`), **Mistral / Mixtral** (`8 / 11`), **DeepSeek** (`6 / 12`, primarily R1-Distill and Lite variants), **Gemma** (`5 / 7`), and **Phi** (`5 / 6`). Frontier MoE models in DeepSeek, Qwen, Llama, GLM, and Kimi require 80GB+ or multi-GPU clusters.

---

## 3. Related CloudGPU Resources

- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Family Deep-Dive Guides:** [DeepSeek-R1](./DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.md) · [Qwen3](./QWEN3-FAMILY-VRAM-GUIDE.md) · [Llama 3 & 4](./LLAMA-3-AND-4-VRAM-GUIDE.md) · [Gemma 3 & Mistral](./GEMMA-3-AND-MISTRAL-VRAM-GUIDE.md) · [GPT-OSS](./GPT-OSS-120B-AND-20B-VRAM-GUIDE.md) · [GLM-4.5 & Kimi K2](./GLM-4-5-AND-KIMI-K2-VRAM-GUIDE.md)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
