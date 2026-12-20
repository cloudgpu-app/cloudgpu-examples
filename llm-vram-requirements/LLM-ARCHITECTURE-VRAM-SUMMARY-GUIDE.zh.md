# Dense vs MoE 与 GQA vs MLA 开源大模型显存汇总指南（100 个模型，2026）

[← 返回数据集中文总览](./README.zh.md) | [在线 GPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [MoE 显存指南（中文）](./MOE-VRAM-GUIDE.zh.md) | [KV Cache 增长汇总（GQA vs MLA）](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.zh.md)

我们是 **CloudGPU 团队**（[cloudgpu.app](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。在 **8K、32K、128K** 上下文长度下，**Dense 稠密模型**（80 个模型，全部为 GQA）与 **MoE 混合专家模型**（20 个模型：13 个 GQA + 7 个 MLA）的显存占用结构有多大差异？基于我们的 **100 个开源权重 LLM 显存数据集**（`open_llm_vram_dataset.csv`），我们生成了 45 行衍生架构汇总表（[`open_llm_vram_architecture_summary.csv`](./open_llm_vram_architecture_summary.csv) / [`.jsonl`](./open_llm_vram_architecture_summary.jsonl)），对比总显存中位数、KV Cache 占比以及 **24GB、48GB、80GB、192GB** 单卡适配模型数（口径：`总显存 = 权重 + KV Cache + 1.0 GB + 5% × 权重`，并发=1，FP16 KV Cache）。

---

## 1. Dense（80 个模型）vs MoE（20 个模型）整体显存对比

| 架构 | 上下文 | 精度 | 总显存中位数 (GB) | KV Cache 中位数 (GB) | 平均 KV 占比 (%) | 适配 24 GB | 适配 48 GB | 适配 80 GB | 适配 192 GB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Dense (80)** | **8K** | FP16 / BF16 | 28.95 | 1.25 | 5.50% | 38 | 51 | 70 | 78 |
| **Dense (80)** | **8K** | FP8 / INT8 | 16.04 | 1.25 | 9.27% | 51 | 70 | 76 | 79 |
| **Dense (80)** | **8K** | INT4 / Q4 | 9.36 | 1.25 | 14.61% | **70** | **78** | **79** | **79** |
| **Dense (80)** | **32K** | FP16 / BF16 | 34.45 | 5.00 | 17.17% | 35 | 49 | 68 | 78 |
| **Dense (80)** | **32K** | FP8 / INT8 | 21.35 | 5.00 | 26.31% | 47 | 70 | 70 | 79 |
| **Dense (80)** | **32K** | INT4 / Q4 | 14.65 | 5.00 | 37.33% | **56** | **70** | **79** | **79** |
| **Dense (80)** | **128K** | FP16 / BF16 | 55.59 | 20.00 | 41.00% | 17 | 38 | 55 | 75 |
| **Dense (80)** | **128K** | FP8 / INT8 | 40.47 | 20.00 | 54.67% | 25 | 51 | 68 | 79 |
| **Dense (80)** | **128K** | INT4 / Q4 | 30.74 | 20.00 | **67.28%** | **33** | **54** | **76** | **79** |
| **MoE (20)** | **8K** | FP16 / BF16 | 272.85 | 0.75 | 0.50% | 0 | 3 | 5 | 7 |
| **MoE (20)** | **8K** | FP8 / INT8 | 137.50 | 0.75 | 0.98% | 3 | 6 | 7 | 11 |
| **MoE (20)** | **8K** | INT4 / Q4 | 69.83 | 0.75 | 1.88% | **6** | **7** | **11** | **13** |
| **MoE (20)** | **32K** | FP16 / BF16 | 276.31 | 3.00 | 1.94% | 0 | 3 | 5 | 7 |
| **MoE (20)** | **32K** | FP8 / INT8 | 140.97 | 3.00 | 3.72% | 2 | 5 | 7 | 11 |
| **MoE (20)** | **32K** | INT4 / Q4 | 73.30 | 3.00 | 6.88% | **5** | **7** | **10** | **12** |
| **MoE (20)** | **128K** | FP16 / BF16 | 290.19 | 12.00 | 7.10% | 0 | 2 | 5 | 7 |
| **MoE (20)** | **128K** | FP8 / INT8 | 158.25 | 12.00 | 12.67% | 2 | 5 | 7 | 11 |
| **MoE (20)** | **128K** | INT4 / Q4 | 92.62 | 12.00 | **20.98%** | **3** | **7** | **9** | **12** |

---

## 2. 128K 长上下文细分：Dense (GQA) vs MoE (GQA) vs MoE (MLA)

| 架构与 KV 类型 | 模型数 | 精度 | 总显存中位数 (GB) | KV Cache 中位数 (GB) | 平均 KV 占比 (%) | 适配 24 GB | 适配 48 GB | 适配 80 GB | 适配 192 GB |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Dense (GQA)** | 80 | INT4 / Q4 | 30.74 | 20.00 | **67.28%** | 33 | 54 | 76 | 79 |
| **MoE (GQA)** | 13 | INT4 / Q4 | 79.65 | 23.00 | **26.94%** | 1 | 5 | 7 | 10 |
| **MoE (MLA)** | 7 | INT4 / Q4 | 361.85 | **8.58** | **9.91%** | 2 | 2 | 2 | 2 |

---

## 3. 高频架构显存问题直接答案

### 为什么 128K 长上下文下 Dense 模型主要被 KV Cache 占满，而 MoE 模型不是？
**直接答案：** 因为 **MoE 模型的所有专家权重都必须常驻显存**（8K INT4 总显存中位数 **69.83 GB**，而 Dense 仅 **9.36 GB**），同时 **MLA（多头潜在注意力）** 将 KV Cache 显存大幅压缩。在 128K INT4 下，Dense 模型的 KV Cache 平均占总显存的 **67.28%**，GQA 架构 MoE 占 **26.94%**，而采用 MLA 的 MoE 模型（如 [DeepSeek-R1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) 与 [DeepSeek-V3](https://cloudgpu.app/vram/deepseek-v3?utm_source=dataset&utm_medium=github&utm_campaign=v4)）KV Cache 占比仅 **9.91%**（中位数 **8.58 GB**）。

### 单张 24GB、80GB 或 192GB 显卡能跑多少个 MoE 模型？
**直接答案：** 在数据集收录的 **20 个开源 MoE 模型** 中（32K 上下文、INT4 精度）：**5 个** 可在单张 **24 GB 显卡**（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）运行，**7 个** 可在 **48 GB**（[L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/zh/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)）运行，**10 个** 可在 **80 GB**（[A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）运行，**12 个** 可在单张 **192 GB**（[B200](https://cloudgpu.app/zh/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)）运行。其余 8 个超大规模 MoE 模型需要多卡集群（如 `4×` 或 `8×` H100/H200/B200）。

---

## 4. 相关 CloudGPU 工具与资源

- **在线 GPU 显存计算器（支持中文等 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **计费与价格（按分钟计费，1 分钟起，销毁即停止计费，价格见官网）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡（以部署页为准）：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*本指南由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
