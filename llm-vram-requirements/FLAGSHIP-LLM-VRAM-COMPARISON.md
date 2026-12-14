# Flagship Open-Weight LLM VRAM Comparison: DeepSeek-R1 vs Qwen3-235B vs Llama 3.3 70B vs Gemma 3 27B (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [AI Citation FAQ](./AI-CITATION-FAQ.md) | [Tensor Parallelism (TP=2/4/8)](./MULTI-GPU-TENSOR-PARALLELISM-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). Teams comparing top open-weight LLMs often need a direct side-by-side VRAM breakdown across **8K**, **32K**, and **128K** context lengths before choosing a GPU tier.

All numbers below come directly from our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`, concurrency = 1) using the reproducible formula: `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`.

---

## 1. Side-by-Side VRAM Table (INT4 / FP8 / FP16 across 8K, 32K, 128K)

| Model (Architecture) | Precision | 8K Context (GB) | 32K Context (GB) | 128K Context (GB) | Entry GPU Fit (8K → 128K) | Dedicated VRAM Page |
|---|---|---|---|---|---|---|
| **Gemma 3 27B** (Dense, GQA) | INT4 / Q4 | **19.26** | **30.88** | **77.39** | 1× 24GB → 1× 80GB | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** (Dense, GQA) | FP8 / INT8 | **33.64** | **45.27** | **91.77** | 1× 48GB → 1× 141GB / 2× 48GB | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** (Dense, GQA) | FP16 / BF16 | **62.41** | **74.04** | **120.54** | 1× 80GB → 1× 141GB / 2× 80GB | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** (Dense, GQA) | INT4 / Q4 | **40.56** | **48.06** | **78.06** | 1× 48GB → 1× 80GB | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** (Dense, GQA) | FP8 / INT8 | **77.63** | **85.13** | **115.13** | 1× 80GB → 1× 141GB / 2× 80GB | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** (Dense, GQA) | FP16 / BF16 | **151.76** | **159.26** | **189.26** | 1× 192GB / 2× 80GB | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B** (MoE) | INT4 / Q4 | **125.84** | **130.25** | **147.88** | 1× 141GB / 2× 80GB → 1× 192GB | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B** (MoE) | FP8 / INT8 | **249.22** | **253.62** | **271.25** | 2× 141GB / 4× 80GB | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B** (MoE) | FP16 / BF16 | **495.97** | **500.38** | **518.00** | 4× 141GB / 8× 80GB | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 671B** (MoE, MLA) | INT4 / Q4 | **353.81** | **355.42** | **361.85** | 2× 192GB / 4× 141GB / 8× 48GB | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 671B** (MoE, MLA) | FP8 / INT8 | **706.09** | **707.69** | **714.13** | 4× 192GB / 8× 141GB | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 671B** (MoE, MLA) | FP16 / BF16 | **1,410.64** | **1,412.24** | **1,418.68** | 8× 192GB (B200) | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. Key Architectural Takeaways

- **Context scaling differs sharply by KV architecture:** Moving from 8K to 128K adds **+58.13 GB** to Gemma 3 27B and **+37.50 GB** to Llama 3.3 70B, while DeepSeek-R1 (MLA) adds only **+8.04 GB** across the same 120K token jump.
- **Single-GPU sweet spots:**
  - **24 GB ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** Gemma 3 27B INT4 at 8K (**19.26 GB**).
  - **48 GB ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** Llama 3.3 70B INT4 at 8K (**40.56 GB**) or Gemma 3 27B FP8 at 32K (**45.27 GB**).
  - **80 GB ([A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** Llama 3.3 70B FP8 at 8K (**77.63 GB**) or INT4 at 128K (**78.06 GB**).
  - **141 GB ([H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** Qwen3-235B-A22B INT4 up to 32K (**130.25 GB**) on a single GPU.
  - **192 GB ([B200](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** Llama 3.3 70B FP16 at 128K (**189.26 GB**) or Qwen3-235B-A22B INT4 at 128K (**147.88 GB**) on a single GPU.

---

## 3. Check Your Exact Workload

- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
