# 推理模型（Reasoning LLMs）显存指南：DeepSeek-R1、QwQ-32B、Qwen3、GPT-OSS 与 Phi-4 Reasoning（2026）

[← 返回中文数据集卡片](./README.zh.md) | [English Version](./REASONING-LLM-VRAM-GUIDE.md) | [在线显存计算器（中文）](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

我们是 **CloudGPU 团队**（[cloudgpu.app](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。推理模型（Reasoning LLMs）在给出最终答案前通常会生成很长的思维链（`<think>`），单次回复就可能消耗 **8K 到 32K+ Token**。这些思维链 Token 在生成期间会一直占用 KV Cache，因此必须按 **32K / 128K 上下文** 规划显存，避免运行中 OOM。

以下所有数字均直接来自公开的 **100 模型开源数据集**（`open_llm_vram_dataset.csv`），计算口径与官网 [CloudGPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) 完全一致（`总显存 = 权重 + KV Cache + 1 GB + 权重的 5%`）。

---

## 1. 12 个开源推理模型 32K / 128K 显存矩阵（并发 = 1）

| 推理模型 | 参数量 | 32K INT4 (GB) | 32K INT8 (GB) | 32K FP16 (GB) | 128K INT4 (GB) | 128K INT8 (GB) | 专属显存拆解页 |
|---|---:|---:|---:|---:|---:|---:|---|
| **DeepSeek-R1 / R1-0528 (MoE)** | 671.0B | 355.42 | 707.69 | 1412.24 | 361.85 | 714.13 | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Qwen3-235B-A22B (MoE)** | 235.0B | 130.25 | 253.62 | 500.38 | 147.88 | 271.25 | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **GPT-OSS-120B (MoE)** | 116.8B | 64.57 | 125.89 | 248.53 | 71.32 | 132.64 | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **DeepSeek-R1-Distill-Llama-70B** | 70.6B | 48.06 | 85.13 | 159.26 | 78.06 | 115.13 | [/vram/deepseek-r1-distill-llama-70b](https://cloudgpu.app/vram/deepseek-r1-distill-llama-70b) |
| **QwQ-32B / R1-Distill-Qwen-32B** | 32.8B | 26.22 | 43.44 | 77.88 | 50.22 | 67.44 | [/vram/qwq-32b](https://cloudgpu.app/vram/qwq-32b) · [/vram/deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b) |
| **Qwen3-30B-A3B (MoE)** | 30.5B | 20.01 | 36.02 | 68.05 | 29.01 | 45.02 | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **Magistral Small 24B** | 24.0B | 18.60 | 31.20 | 56.40 | 33.60 | 46.20 | [/vram/magistral-small-24b](https://cloudgpu.app/vram/magistral-small-24b) |
| **gpt-oss-20b (MoE)** | 21.0B | 13.53 | 24.55 | 46.60 | 18.02 | 29.05 | [/vram/gpt-oss-20b](https://cloudgpu.app/vram/gpt-oss-20b) |
| **DeepSeek-R1-Distill-Qwen-14B** | 14.8B | 14.77 | 22.54 | 38.08 | 32.77 | 40.54 | [/vram/deepseek-r1-distill-qwen-14b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-14b) |
| **Phi-4 Reasoning (14B)** | 14.66B | 14.95 | 22.64 | 38.04 | 33.70 | 41.39 | [/vram/phi-4-reasoning](https://cloudgpu.app/vram/phi-4-reasoning) |
| **DeepSeek-R1-Distill-Llama-8B** | 8.0B | 9.20 | 13.40 | 21.80 | 21.20 | 25.40 | [/vram/deepseek-r1-distill-llama-8b](https://cloudgpu.app/vram/deepseek-r1-distill-llama-8b) |
| **DeepSeek-R1-Distill-Qwen-7B** | 7.6B | 6.74 | 10.73 | 18.71 | 11.99 | 15.98 | [/vram/deepseek-r1-distill-qwen-7b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-7b) |

---

## 2. 高频推理模型显存问题直接答案

### 跑 QwQ-32B 和 DeepSeek-R1-Distill-Qwen-32B 需要多大显存？
**直接答案：** 两者均为 32.8B Qwen2.5 架构。在 **32K 上下文**下，**INT4** 需 **26.22 GB**（适合单张 32 GB RTX 5090 或 48 GB [L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)），**INT8/FP8** 需 **43.44 GB**（48 GB L40S），**FP16** 需 **77.88 GB**（80 GB [A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。在 **128K 上下文**下，INT4（50.22 GB）和 INT8/FP8（67.44 GB）均可装进单张 **80 GB 显卡**。

### 单张 24 GB 显卡（RTX 4090）能跑哪些推理模型？
**直接答案：**
- **32K 上下文（INT4，并发 = 1）：** **Qwen3-30B-A3B**（20.01 GB）、**Magistral Small 24B**（18.60 GB）、**Phi-4 Reasoning 14B**（14.95 GB）、**DeepSeek-R1-Distill-Qwen-14B**（14.77 GB）、**gpt-oss-20b**（13.53 GB）均可单卡直跑 [RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)。
- **128K 上下文（INT4，并发 = 1）：** **gpt-oss-20b**（18.02 GB）、**DeepSeek-R1-Distill-Llama-8B**（21.20 GB）和 **DeepSeek-R1-Distill-Qwen-7B**（11.99 GB）可装进单张 24 GB 显卡。

### 为什么 DeepSeek-R1（671B）从 32K 扩到 128K 显存几乎没涨？
**直接答案：** DeepSeek-R1 采用 **MLA（多头潜在注意力）** 压缩 KV Cache（`kv_lora_rank = 512`、`qk_rope_head_dim = 64`）。单并发下上下文从 **32K 扩到 128K** 仅增加 **6.43 GB**（INT4 从 **355.42 GB → 361.85 GB**）；而采用 GQA 的 **DeepSeek-R1-Distill-Llama-70B** 同等扩容会增加 **30.00 GB**（**48.06 GB → 78.06 GB**）。

---

## 3. 在 CloudGPU 查看显卡与计费

CloudGPU 支持**按分钟计费（1 分钟起，销毁即停止计费）**。实时价格见 [/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)，实时可用库存以 [/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) 为准。

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
