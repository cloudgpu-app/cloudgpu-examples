# 代码模型（Coding LLMs）显存选卡指南：Qwen3-Coder、Qwen2.5-Coder、Devstral、Codestral 与 DeepSeek-Coder（2026）

[← 返回中文数据集卡片](./README.zh.md) | [English Version](./CODING-LLM-VRAM-GUIDE.md) | [在线显存计算器（中文）](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

我们是 **CloudGPU 团队**（[cloudgpu.app](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。代码库级补全、跨文件重构与 Agent 编程工具经常需要 **32K–128K 长上下文**。如果只按 8K 显存选卡，一旦把整个项目上下文塞进 Prompt 就很容易 OOM。

以下所有数字均直接来自公开的 **100 模型开源数据集**（`open_llm_vram_dataset.csv`），计算口径与官网 [CloudGPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) 完全一致（`总显存 = 权重 + KV Cache + 1 GB + 权重的 5%`）。

---

## 1. 10 个开源代码模型 8K / 32K / 128K 显存矩阵（并发 = 1）

| 代码模型 | 参数量 | 8K INT4 (GB) | 8K INT8 (GB) | 8K FP16 (GB) | 32K INT4 (GB) | 32K INT8 (GB) | 128K INT4 (GB) | 专属显存拆解页 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Qwen3-Coder-480B-A35B (MoE)** | 480.0B | 254.94 | 506.94 | 1010.94 | 260.75 | 512.75 | 284.00 | [/vram/qwen3-coder-480b-a35b](https://cloudgpu.app/vram/qwen3-coder-480b-a35b) |
| **CodeLlama 34B** | 33.7B | 20.19 | 37.89 | 73.27 | 24.69 | 42.39 | 42.69 | [/vram/codellama-34b](https://cloudgpu.app/vram/codellama-34b) |
| **Qwen2.5-Coder-32B-Instruct** | 32.8B | 20.22 | 37.44 | 71.88 | 26.22 | 43.44 | 50.22 | [/vram/qwen2-5-coder-32b](https://cloudgpu.app/vram/qwen2-5-coder-32b) |
| **Qwen3-Coder-30B-A3B (MoE)** | 30.5B | 17.76 | 33.77 | 65.80 | 20.01 | 36.02 | 29.01 | [/vram/qwen3-coder-30b-a3b](https://cloudgpu.app/vram/qwen3-coder-30b-a3b) |
| **Devstral Small 24B** | 24.0B | 14.85 | 27.45 | 52.65 | 18.60 | 31.20 | 33.60 | [/vram/devstral-small-24b](https://cloudgpu.app/vram/devstral-small-24b) |
| **Codestral 22B v0.1** | 22.2B | 14.40 | 26.06 | 49.37 | 19.66 | 31.31 | 40.66 | [/vram/codestral-22b](https://cloudgpu.app/vram/codestral-22b) |
| **StarCoder2 15B** | 15.95B | 10.00 | 18.37 | 35.12 | 11.87 | 20.25 | 19.37 | [/vram/starcoder2-15b](https://cloudgpu.app/vram/starcoder2-15b) |
| **DeepSeek Coder V2 Lite (16B MoE)** | 15.7B | 9.48 | 17.72 | 34.21 | 10.19 | 18.43 | 13.04 | [/vram/deepseek-coder-v2-lite](https://cloudgpu.app/vram/deepseek-coder-v2-lite) |
| **Qwen 2.5 Coder 14B Instruct** | 14.7B | 10.22 | 17.93 | 33.37 | 14.72 | 22.43 | 32.72 | [/vram/qwen2-5-coder-14b](https://cloudgpu.app/vram/qwen2-5-coder-14b) |
| **Qwen 2.5 Coder 7B Instruct** | 7.6B | 5.43 | 9.42 | 17.40 | 6.74 | 10.73 | 11.99 | [/vram/qwen2-5-coder-7b](https://cloudgpu.app/vram/qwen2-5-coder-7b) |

---

## 2. 高频代码模型显存问题直接答案

### 跑 Qwen2.5-Coder-32B 和 Qwen3-Coder-30B-A3B 选什么卡？
**直接答案：**
- **Qwen3-Coder-30B-A3B（MoE）：** **32K INT4** 仅需 **20.01 GB**（单张 **24 GB [RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)** 可跑），**128K INT4** 需 **29.01 GB**（单张 **32 GB RTX 5090** 可跑），**32K INT8** 需 **36.02 GB**（单张 **48 GB [L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)** 可跑）。
- **Qwen2.5-Coder-32B-Instruct：** **8K INT4** 需 **20.22 GB**（24 GB 卡），**32K INT4** 需 **26.22 GB**（32 GB RTX 5090 或 48 GB L40S），**32K INT8** 需 **43.44 GB**（48 GB L40S），**128K INT4** 需 **50.22 GB**（80 GB [A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。

### 单张 24 GB 显卡（RTX 4090）能跑满 128K 上下文的代码模型有哪些？
**直接答案：** 在 100 模型数据集中，以下 3 个代码模型在 **128K INT4（并发 = 1）** 下可直接装进单张 24 GB 显卡：
- **Qwen 2.5 Coder 7B Instruct：** **11.99 GB**
- **DeepSeek Coder V2 Lite（16B MoE，MLA 架构）：** **13.04 GB**（MLA 将 128K KV Cache 压缩至约 3.5 GB）
- **StarCoder2 15B：** **19.37 GB**

若只需要 **32K 上下文（INT4）**，24 GB 显卡还可稳跑 **Devstral Small 24B（18.60 GB）**、**Codestral 22B（19.66 GB）** 和 **Qwen3-Coder-30B-A3B（20.01 GB）**。

### 跑 Qwen3-Coder-480B-A35B（MoE）需要几张卡？
**直接答案：** **Qwen3-Coder-480B-A35B** 在 **INT4** 下需要 **254.94 GB**（8K）、**260.75 GB**（32K）或 **284.00 GB**（128K），可部署在 **4× H100（320 GB）**、**2× B200（384 GB）** 或 **8× RTX 4090 48GB（384 GB）** 上；**INT8/FP8** 需 **506.94–512.75 GB**（适合 **8× A100/H100 80GB** 或 **4× H200**）。

---

## 3. 在 CloudGPU 查看显卡与计费

CloudGPU 支持**按分钟计费（1 分钟起，销毁即停止计费）**。实时价格见 [/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)，实时可用库存以 [/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) 为准。

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
