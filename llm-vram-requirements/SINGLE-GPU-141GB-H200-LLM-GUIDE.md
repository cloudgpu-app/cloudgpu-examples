# Single 141GB H200 GPU LLM Guide: 70B–235B VRAM & Long-Context Capacity (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Single 80GB GPU Guide](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.md) | [H100 vs H200 vs B200 Guide](./DATACENTER-GPU-H100-H200-B200-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). A single **NVIDIA H200 141GB** provides **141 GB of HBM3e VRAM** and native **FP8 Tensor Cores**, allowing teams to run **70B–72B models in FP8 at 128K context**, **109B–123B models in FP8**, and **Qwen3-235B-A22B in INT4** on **1× GPU** without multi-GPU tensor parallelism overhead.

All numbers below come directly from our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`, single-user, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. How Many of the 100 Open-Weight LLMs Fit on 1× 141GB H200?

| Precision | 8K Context (≤ 141 GB) | 32K Context (≤ 141 GB) | 128K Context (≤ 141 GB) | Delta vs 1× 80GB (128K) |
|---|---|---|---|---|
| **INT4 / AWQ / GPTQ (4-bit)** | **91 / 100** | **91 / 100** | **90 / 100** | +5 models |
| **FP8 / INT8 (8-bit)** | **89 / 100** | **88 / 100** | **88 / 100** | +13 models |
| **FP16 / BF16 (16-bit)** | **77 / 100** | **77 / 100** | **77 / 100** | +17 models |

---

## 2. Representative 70B–235B Models Unlocked on 1× 141GB H200

| Model | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP8 128K (GB) | Single 141GB H200 Fit Summary | Dedicated VRAM Page |
|---|---|---|---|---|---|---|---|
| **Llama 3.3 70B Instruct** | **40.56** | **48.06** | **77.63** | **85.13** | **115.13** | Fits FP8 up to 128K on 1× H200 | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B-Instruct** | **41.67** | **49.17** | **79.84** | **87.34** | **117.34** | Fits FP8 up to 128K on 1× H200 | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Scout (17B×16E MoE)** | **59.73** | **64.22** | **116.95** | **121.45** | **139.45** | Fits FP8 up to 128K (tight) on 1× H200 | [llama-4-scout](https://cloudgpu.app/vram/llama-4-scout?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Large 123B (2411)** | **68.33** | **76.58** | **132.90** | 141.15 | 174.15 | Fits FP8 8K & INT4 32K on 1× H200 (FP8 32K fits 1× 192GB B200) | [mistral-large-123b](https://cloudgpu.app/vram/mistral-large-123b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x22B (141B MoE)** | **76.78** | **82.03** | 150.80 | 156.05 | 177.05 | Fits INT4 8K & 32K on 1× H200 (FP8 fits 1× 192GB B200) | [mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | **125.84** | **130.25** | 249.22 | 253.62 | 271.25 | Fits INT4 8K & 32K on 1× H200 (FP8 fits 2× H200) | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. Deployment & Calculator Links

- **Rent H200 141GB:** [https://cloudgpu.app/rent-h200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
