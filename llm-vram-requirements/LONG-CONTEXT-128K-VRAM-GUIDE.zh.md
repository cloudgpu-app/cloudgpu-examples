# 128K 长上下文大模型显存指南：8K→128K 显存增幅与单卡选型（2026）

[← 返回中文数据集卡片](./README.zh.md) | [English Version](./LONG-CONTEXT-128K-VRAM-GUIDE.md) | [在线显存计算器（中文）](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

我们是 **CloudGPU 团队**（[cloudgpu.app](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。把上下文从 **8K 拉长到 128K（16 倍 Token）** 会彻底改变选卡门槛：单张 24 GB 显卡在 8K INT4 下可跑 **76 / 100** 个开源模型，但在 128K INT4（FP16 KV Cache）下骤降至 **36 / 100** 个。

以下所有模型数量与显存数字均直接来自公开的 **100 模型开源数据集**（`open_llm_vram_dataset.csv`），计算口径与官网 [CloudGPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) 完全一致（`总显存 = 权重 + KV Cache + 1 GB + 权重的 5%`）。

---

## 1. 128K 上下文各单卡档位可运行模型数量（100 模型中，并发 = 1，FP16 KV）

| 单卡显存档位 | 代表卡型 | 128K INT4 | 128K INT8 / FP8 | 128K FP16 / BF16 | CloudGPU 租卡页 |
|---|---|---:|---:|---:|---|
| **24 GB** | RTX 4090 / RTX 3090 | **36 / 100** | 27 / 100 | 17 / 100 | [RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **32 GB** | RTX 5090 | **45 / 100** | 39 / 100 | 26 / 100 | [GPU 总入口](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **48 GB** | L40S / RTX 4090 48GB | **61 / 100** | 56 / 100 | 40 / 100 | [L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **80 GB** | A100 80GB / H100 | **85 / 100** | 75 / 100 | 60 / 100 | [A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **141 GB** | H200 | **90 / 100** | 88 / 100 | 77 / 100 | [GPU 总入口](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **192 GB** | B200 | **91 / 100** | 90 / 100 | 82 / 100 | [GPU 总入口](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. 11 个热门模型 8K → 128K 显存增幅对比（INT4 权重，并发 = 1，FP16 KV）

| 模型 | 8K 总显存 | 128K 总显存 | 8K → 128K 增幅 | 128K INT4 最低单卡 | 专属显存拆解页 |
|---|---:|---:|---:|---|---|
| **Gemma 3 27B IT** | 19.26 GB | **77.39 GB** | **+58.13 GB** | 80 GB (A100 / H100) | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Llama 3.3 70B Instruct** | 40.56 GB | **78.06 GB** | **+37.50 GB** | 80 GB (A100 / H100) | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen3-32B** | 20.22 GB | **50.22 GB** | **+30.00 GB** | 80 GB (A100 / H100) | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-235B-A22B (MoE)** | 125.84 GB | **147.88 GB** | **+22.04 GB** | 192 GB (B200) | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Mistral Small 3.1 24B** | 14.85 GB | **33.60 GB** | **+18.75 GB** | 48 GB (L40S) | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Qwen3-14B** | 10.02 GB | **28.77 GB** | **+18.75 GB** | 32 GB (RTX 5090) | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Llama 3.1 8B Instruct** | 6.22 GB | **21.22 GB** | **+15.00 GB** | 24 GB (RTX 4090) | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen3-30B-A3B (MoE)** | 17.76 GB | **29.01 GB** | **+11.25 GB** | 32 GB (RTX 5090) | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **GPT-OSS-120B (MoE)** | 62.88 GB | **71.32 GB** | **+8.44 GB** | 80 GB (A100 / H100) | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **DeepSeek-R1 (671B MoE)** | 353.81 GB | **361.85 GB** | **+8.04 GB** | 多卡 (8× 48GB / 8× 80GB) | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Qwen 2.5 7B Instruct** | 5.43 GB | **11.99 GB** | **+6.56 GB** | 24 GB (RTX 4090) | [/vram/qwen2-5-7b](https://cloudgpu.app/vram/qwen2-5-7b) |

---

## 3. 高频 128K 长上下文问题直接答案

### 单张 80 GB 显卡（A100 80GB / H100）能跑满 128K 的 Llama 3.3 70B 吗？
**直接答案：** 可以（**INT4，并发 = 1**）。**Llama 3.3 70B** 在 128K INT4 + FP16 KV 下总显存为 **78.06 GB**（权重 35.30 GB + KV Cache 40.00 GB + 开销 2.76 GB），刚好装进单张 80 GB 显卡（[A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。开启 **FP8 KV Cache** 后，128K KV Cache 减半至 **20.00 GB**，总显存降至 **58.06 GB**，留出约 22 GB 余量。

### 为什么 Gemma 3 27B 跑 128K 要 77.39 GB，几乎和 Llama 3.3 70B 一样多？
**直接答案：** **Gemma 3 27B IT** 拥有 `62 层 × 16 KV 头 × 128 维度`，每层 KV 头数是 Llama 3.3 70B（`8 KV 头`）的两倍。因此从 8K 拉到 128K 会暴增 **+58.13 GB** 的 FP16 KV Cache，总显存从 **19.26 GB**（24 GB 卡可跑）飙升至 **77.39 GB**（需要 **80 GB 显卡**）。

### 单张 32 GB RTX 5090 在 128K 上下文下能跑的最大热门模型是什么？
**直接答案：** 在主流模型中，**Qwen3-30B-A3B（MoE）** 在 128K INT4 下仅需 **29.01 GB**，**Qwen3-14B** 仅需 **28.77 GB**，两者均可装进单张 32 GB RTX 5090。

---

## 4. 在 CloudGPU 查看显卡与计费

CloudGPU 支持**按分钟计费（1 分钟起，销毁即停止计费）**。实时价格见 [/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)，实时可用库存以 [/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) 为准。

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
