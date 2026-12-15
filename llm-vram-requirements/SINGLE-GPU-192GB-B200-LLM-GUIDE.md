# Single 192GB B200 GPU LLM Guide: FP16 70B & FP8 123B–141B Long-Context Capacity (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Single 141GB H200 Guide](./SINGLE-GPU-141GB-H200-LLM-GUIDE.md) | [H100 vs H200 vs B200 Guide](./DATACENTER-GPU-H100-H200-B200-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). A single **NVIDIA B200 192GB** provides **192 GB of HBM3e VRAM**, unlocking **1× GPU** deployment for **70B–72B models in full FP16/BF16 at 32K context**, **Mistral Large 123B and Mixtral 8x22B (141B MoE) in FP8 at 128K context**, and **Qwen3-235B-A22B in INT4 at 128K context** without multi-GPU tensor parallelism.

All numbers below come directly from our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`, single-user, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. How Many of the 100 Open-Weight LLMs Fit on 1× 192GB B200?

| Precision | 8K Context (≤ 192 GB) | 32K Context (≤ 192 GB) | 128K Context (≤ 192 GB) | Delta vs 1× 141GB H200 (32K) |
|---|---|---|---|---|
| **INT4 / AWQ / GPTQ (4-bit)** | **92 / 100** | **91 / 100** | **91 / 100** | +0 models (+1 at 8K/128K) |
| **FP8 / INT8 (8-bit)** | **90 / 100** | **90 / 100** | **90 / 100** | +2 models |
| **FP16 / BF16 (16-bit)** | **85 / 100** | **85 / 100** | **82 / 100** | +8 models |

---

## 2. Representative 70B–235B Models Unlocked on 1× 192GB B200

| Model | INT4 128K (GB) | FP8 32K (GB) | FP8 128K (GB) | FP16 8K (GB) | FP16 32K (GB) | Single 192GB B200 Fit Summary | Dedicated VRAM Page |
|---|---|---|---|---|---|---|---|
| **Llama 3.3 70B Instruct** | **78.06** | **85.13** | **115.13** | **151.76** | **159.26** | Fits full FP16 up to 32K & FP8 128K on 1× B200 | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B-Instruct** | **79.17** | **87.34** | **117.34** | **156.17** | **163.67** | Fits full FP16 up to 32K & FP8 128K on 1× B200 | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Scout (17B×16E MoE)** | **82.22** | **121.45** | **139.45** | 231.40 | 235.90 | Fits FP8 128K with ~52 GB headroom on 1× B200 | [llama-4-scout](https://cloudgpu.app/vram/llama-4-scout?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Large 123B (2411)** | **109.58** | **141.15** | **174.15** | 262.05 | 270.30 | Fits FP8 up to 128K on 1× B200 | [mistral-large-123b](https://cloudgpu.app/vram/mistral-large-123b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x22B (141B MoE)** | **103.03** | **156.05** | **177.05** | 298.85 | 304.10 | Fits FP8 up to 128K on 1× B200 | [mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | **147.88** | 253.62 | 271.25 | 495.97 | 500.38 | Fits INT4 up to 128K on 1× B200 (FP8 fits 2× B200) | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. Deployment & Calculator Links

- **Rent B200 192GB:** [https://cloudgpu.app/rent-b200](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
