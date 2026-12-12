# MoE 混合专家模型显存指南与“激活参数”误区解析（2026）

[← 返回中文数据集卡片](./README.zh.md) | [English Version](./MOE-VRAM-GUIDE.md) | [在线显存计算器（中文）](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

我们是 **CloudGPU 团队**（[cloudgpu.app](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。部署 MoE（混合专家）开源大模型时，最常见的误区是按**激活参数量（Active Parameters）**而不是**总参数量（Total Parameters）**来估算显存。

**核心结论：** **激活参数决定推理算力与生成速度，总参数决定 GPU 显存占用。** 因为路由器随时可能将任意 Token 分发给任意专家，满速 GPU 推理要求**所有专家权重全部常驻显存**（除非手动卸载到 CPU 内存并承受明显掉速）。

以下所有数字均直接来自公开的 **100 模型开源数据集**（`open_llm_vram_dataset.csv`，`32K` 上下文、`并发 = 1`、FP16 KV Cache），计算口径与官网 [CloudGPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) 完全一致（`总显存 = 总参数权重 + KV Cache + 1 GB + 权重的 5%`）。

---

## 1. 12 个主流 MoE 开源模型 32K 上下文显存矩阵（并发 = 1）

| MoE 模型 | 总参数量 | KV 架构 | FP16 / BF16 (GB) | FP8 / INT8 (GB) | INT4 / Q4 (GB) | INT4 @ 32K 建议卡型 | 专属显存拆解页 |
|---|---:|---|---:|---:|---:|---|---|
| **Kimi K2 (1T MoE)** | 1000.0B | MLA | 2,103.14 | 1,053.14 | **528.14** | 4× B200 (768 GB) / 8× H100 (640 GB) | [/vram/kimi-k2](https://cloudgpu.app/vram/kimi-k2) |
| **DeepSeek-R1 (671B MoE)** | 671.0B | MLA | 1,412.24 | 707.69 | **355.42** | 2× B200 (384 GB) / 8× RTX 4090 48GB (384 GB) | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Llama 4 Maverick (17B×128E)** | 400.0B | GQA | 847.00 | 427.00 | **217.00** | 2× H200 (282 GB) / 4× H100 (320 GB) | [/vram/llama-4-maverick](https://cloudgpu.app/vram/llama-4-maverick) |
| **GLM-4.5 (355B MoE)** | 355.0B | GQA | 758.00 | 385.25 | **198.88** | 2× H200 (282 GB) / 4× H100 (320 GB) | [/vram/glm-4-5](https://cloudgpu.app/vram/glm-4-5) |
| **Qwen3-235B-A22B (MoE)** | 235.0B | GQA | 500.38 | 253.62 | **130.25** | 1× H200 (141 GB) / 2× H100 (160 GB) | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Mixtral 8x22B Instruct** | 141.0B | GQA | 304.10 | 156.05 | **82.03** | 1× H200 (141 GB) / 2× L40S (96 GB) | [/vram/mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b) |
| **GPT-OSS-120B (MoE)** | 116.8B | GQA | 248.53 | 125.89 | **64.57** | 1× A100 80GB / 1× H100 (80 GB) | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **Llama 4 Scout (17B×16E)** | 109.0B | GQA | 235.90 | 121.45 | **64.22** | 1× A100 80GB / 1× H100 (80 GB) | [/vram/llama-4-scout](https://cloudgpu.app/vram/llama-4-scout) |
| **GLM-4.5-Air (106B MoE)** | 106.0B | GQA | 229.35 | 118.05 | **62.40** | 1× A100 80GB / 1× H100 (80 GB) | [/vram/glm-4-5-air](https://cloudgpu.app/vram/glm-4-5-air) |
| **Mixtral 8x7B Instruct** | 46.7B | GQA | 103.07 | 54.04 | **29.52** | 1× RTX 5090 (32 GB) / 1× L40S (48 GB) | [/vram/mixtral-8x7b](https://cloudgpu.app/vram/mixtral-8x7b) |
| **Qwen3-30B-A3B (MoE)** | 30.5B | GQA | 68.05 | 36.02 | **20.01** | 1× RTX 4090 (24 GB) / 1× RTX 3090 (24 GB) | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **gpt-oss-20b (MoE)** | 21.0B | GQA | 46.60 | 24.55 | **13.53** | 1× RTX 4090 (24 GB) / 1× RTX 3090 (24 GB) | [/vram/gpt-oss-20b](https://cloudgpu.app/vram/gpt-oss-20b) |

---

## 2. 高频 MoE 显存问题直接答案

### 为什么 Qwen3-30B-A3B 每次只激活 3B 参数，INT4 却要 20.01 GB 显存？
**直接答案：** 因为全部 **30.5B 总参数**都必须驻留在显存中：
- **INT4 @ 32K：** `15.25 GB` 权重（`30.5B × 4 ÷ 8`）+ `3.00 GB` KV Cache + `1.76 GB` 开销 = **20.01 GB**，可装进单张 **24 GB 显卡**（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。
- **FP8 / INT8 @ 32K：** 需 **36.02 GB**（单张 48 GB [L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)）；**FP16 @ 32K** 需 **68.05 GB**（单张 80 GB [A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。

### Qwen3-235B-A22B 能单卡跑吗？
**直接答案：** 可以，在 **INT4 @ 32K** 下总显存为 **130.25 GB**（权重 117.50 GB + KV Cache 5.88 GB + 开销 6.88 GB），可装进单张 **141 GB H200** 或 **192 GB B200**，也可以用 **2× H100（160 GB）**。**FP8 @ 32K** 需 **253.62 GB**（2× H200 或 4× H100）。

### 为什么 DeepSeek-R1（671B）在 32K 上下文下 KV Cache 只有 2.14 GB？
**直接答案：** DeepSeek-R1 采用 **MLA（多头潜在注意力）** 将 KV Cache 压缩为低秩潜在向量，32K 单并发下 KV Cache 仅 **2.14 GB**（比很多 32B GQA 模型还小）。但权重仍占绝对大头：INT4 权重 335.50 GB（总计 **355.42 GB**），FP8 权重 671.00 GB（总计 **707.69 GB**），FP16 权重 1,342.00 GB（总计 **1,412.24 GB**）。

---

## 3. 在 CloudGPU 查看显卡与计费

CloudGPU 支持**按分钟计费（1 分钟起，销毁即停止计费）**。实时价格见 [/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)，实时可用库存以 [/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) 为准。

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
