# 单卡显存档位选型指南：24 GB / 32 GB / 48 GB / 80 GB / 141 GB / 192 GB（2026）

[← 返回中文数据集卡片](./README.zh.md) | [English Version](./GPU-TIER-SELECTION-GUIDE.md) | [在线显存计算器（中文）](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

我们是 **CloudGPU 团队**（[cloudgpu.app](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。选对单卡显存档位，决定了哪些开源大模型无需多卡张量并行即可直接运行，以及 KV Cache 还能留出多少上下文余量。

以下所有模型数量与显存数字均直接来自公开的 **100 个开源权重 LLM 显存数据集**（`open_llm_vram_dataset.csv`），计算口径与官网 [CloudGPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) 完全一致（`总显存 = 权重 + KV Cache + 1 GB + 权重的 5%`）。

---

## 1. 各单卡档位可运行多少个开源大模型？（100 模型数据集，并发 = 1，FP16 KV）

| 单卡显存档位 | 代表卡型 | 8K INT4 | 8K INT8/FP8 | 8K FP16 | 32K INT4 | 32K INT8/FP8 | 32K FP16 | CloudGPU 租卡页 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **24 GB** | RTX 4090 / RTX 3090 | **76 / 100** | 54 / 100 | 38 / 100 | **61 / 100** | 49 / 100 | 35 / 100 | [RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **32 GB** | RTX 5090 | **77 / 100** | 59 / 100 | 42 / 100 | **76 / 100** | 58 / 100 | 38 / 100 | [GPU 总入口](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **48 GB** | L40S / RTX 4090 48GB | **85 / 100** | 76 / 100 | 54 / 100 | **77 / 100** | 75 / 100 | 52 / 100 | [L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **80 GB** | A100 80GB / H100 | **90 / 100** | 83 / 100 | 75 / 100 | **89 / 100** | 77 / 100 | 73 / 100 | [A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **141 GB** | H200 | **91 / 100** | 89 / 100 | 77 / 100 | **91 / 100** | 88 / 100 | 77 / 100 | [GPU 总入口](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **192 GB** | B200 | **92 / 100** | 90 / 100 | 85 / 100 | **91 / 100** | 90 / 100 | 85 / 100 | [GPU 总入口](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. 9 个热门模型 32K 上下文单卡选型表（并发 = 1）

| 模型 | INT4 总显存 | INT4 最低单卡 | INT8/FP8 总显存 | INT8/FP8 最低单卡 | FP16/BF16 总显存 | FP16 最低单卡 | 专属显存拆解页 |
|---|---:|---|---:|---|---:|---|---|
| **Llama 3.1 8B Instruct** | 9.22 GB | 24 GB (RTX 4090) | 13.43 GB | 24 GB (RTX 4090) | 21.86 GB | 24 GB (RTX 4090) | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Mistral Small 3.1 24B** | 18.60 GB | 24 GB (RTX 4090) | 31.20 GB | 32 GB (RTX 5090) | 56.40 GB | 80 GB (A100 / H100) | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Qwen3-30B-A3B (MoE)** | 20.01 GB | 24 GB (RTX 4090) | 36.02 GB | 48 GB (L40S) | 68.05 GB | 80 GB (A100 / H100) | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **Qwen3-32B** | 26.22 GB | 32 GB (RTX 5090) | 43.44 GB | 48 GB (L40S) | 77.88 GB | 80 GB (A100 / H100) | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Gemma 3 27B IT** | 30.88 GB | 32 GB (RTX 5090) | 45.27 GB | 48 GB (L40S) | 74.04 GB | 80 GB (A100 / H100) | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Llama 3.3 70B Instruct** | 48.06 GB | 80 GB (A100 / H100)* | 85.13 GB | 141 GB (H200) | 159.26 GB | 192 GB (B200) | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen2.5-72B-Instruct** | 49.17 GB | 80 GB (A100 / H100)* | 87.34 GB | 141 GB (H200) | 163.67 GB | 192 GB (B200) | [/vram/qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b) |
| **GPT-OSS-120B (MoE)** | 64.57 GB | 80 GB (A100 / H100) | 125.89 GB | 141 GB (H200) | 248.53 GB | 多卡 | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **Qwen3-235B-A22B (MoE)** | 130.25 GB | 141 GB (H200) | 253.62 GB | 多卡 | 500.38 GB | 多卡 | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |

*\*在 8K 上下文（INT4，并发 = 1）下，Llama 3.3 70B（40.56 GB）和 Qwen2.5-72B（41.67 GB）均可装进单张 48 GB 显卡（如 L40S / RTX 4090 48GB）。*

---

## 3. 高频选卡问题直接答案

### 从 24 GB（RTX 4090）升级到 32 GB（RTX 5090）到底多解锁了什么？
**直接答案：** 在 **8K INT4** 下两者接近（76 vs 77 / 100），但在 **32K INT4** 下，**32 GB 单卡多解锁 15 个模型**（**76 / 100** vs **61 / 100**），包括 **Qwen3-32B**（26.22 GB）和 **Gemma 3 27B IT**（30.88 GB）完整 32K 上下文单卡直跑，并能用 **FP8/INT8 跑 Mistral Small 3.1 24B（31.20 GB）**。

### 48 GB（L40S）和 80 GB（A100 / H100）怎么选？
**直接答案：**
- 选 **48 GB**：适合 **24B–32B 模型跑 32K INT8/FP8**（可跑 75 / 100 个模型，如 Qwen3-32B 43.44 GB、Gemma 3 27B IT 45.27 GB），或 **70B–72B 模型跑 8K INT4**（Llama 3.3 70B 仅 40.56 GB）。
- 选 **80 GB**：适合 **70B–72B 模型跑 32K–128K INT4**（Llama 3.3 70B 在 32K 仅占 48.06 GB，留足并发余量）、**120B MoE 跑 INT4**（GPT-OSS-120B 64.57 GB），或 **24B–32B 模型跑满精度 FP16/BF16**（73 / 100 个模型可跑）。

### 哪张单卡能不靠多卡直接跑 70B FP8/FP16 或 235B MoE？
**直接答案：**
- **141 GB（H200）：** 单卡可跑 **Llama 3.3 70B**（85.13 GB）、**Qwen2.5-72B**（87.34 GB）、**GPT-OSS-120B**（125.89 GB）的 **32K FP8/INT8**，以及 **Qwen3-235B-A22B 的 32K INT4（130.25 GB）**。
- **192 GB（B200）：** 单卡可跑 **Llama 3.3 70B（159.26 GB）** 和 **Qwen2.5-72B（163.67 GB）** 的满精度 **32K FP16/BF16**，以及 **GLM-4.5 355B MoE 的 8K INT4（190.25 GB）**。

---

## 4. 在 CloudGPU 查看显卡与计费

CloudGPU 支持**按分钟计费（1 分钟起，销毁即停止计费）**。实时价格见 [/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)，实时可用库存以 [/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) 为准：

- [在线显存计算器（中文）](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [租用 GPU 总入口](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
