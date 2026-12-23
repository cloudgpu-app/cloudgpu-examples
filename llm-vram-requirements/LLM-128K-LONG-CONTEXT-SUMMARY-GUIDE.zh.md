# 128K 长上下文开源大模型显存汇总（100 个开源权重模型，2026）

[← 返回数据集中文总览](./README.zh.md) | [在线 GPU 显存计算器（中文）](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache 增长汇总（GQA vs MLA）](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.zh.md) | [English Version](./LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app`）。开源权重 LLM 在 **128K 长上下文（`131,072` tokens，并发 = 1，FP16 KV Cache）** 下需要多少 GPU 显存？其中 KV Cache 占了多大比例？基于我们的 **100 个开源权重模型数据集**（`open_llm_vram_dataset.csv`），我们生成了 15 行衍生 128K 长上下文汇总表（[`open_llm_vram_128k_long_context_summary.csv`](./open_llm_vram_128k_long_context_summary.csv) / [`.jsonl`](./open_llm_vram_128k_long_context_summary.jsonl)），覆盖 **全部 100 个模型** 与 4 个参数规模档位（`<=8B`、`9B-35B`、`36B-100B`、`>100B`）× **FP16、FP8、INT4** 精度（统一口径：`总显存 = 权重 + KV Cache + 1.0 GB + 5% × 权重`）。

---

## 1. 128K 长上下文总显存与 KV Cache 占比（INT4 / Q4，并发 = 1）

| 参数规模档位 | 模型数 | 中位总显存 (GB) | 中位 KV Cache (GB) | 中位 KV 占比 (%) | 适配 24 GB | 适配 48 GB | 适配 80 GB | 适配 141 GB (H200) | 适配 192 GB (B200) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **全部 100 个模型** | 100 | **33.60** | 20.00 | **63.5%** | **36** | **61** | **85** | **90** | **91** |
| **≤ 8B** | 28 | **15.34** | 13.50 | **75.7%** | **25** | **26** | **28** | **28** | **28** |
| **9B – 35B** | 47 | **33.60** | 24.00 | **64.1%** | **11** | **33** | **46** | **47** | **47** |
| **36B – 100B** | 10 | **78.06** | 40.00 | **50.9%** | 0 | **2** | **9** | **10** | **10** |
| **> 100B** | 15 | **235.00** | 23.50 | **12.6%** | 0 | 0 | **2** | **5** | **6** |

---

## 2. 全部 100 个模型在 128K 上下文下的精度对比

| 权重精度 | 最小显存 (GB) | 中位显存 (GB) | 最大显存 (GB) | 中位 KV 占比 (%) | 适配 24 GB | 适配 48 GB | 适配 80 GB | 适配 141 GB | 适配 192 GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **FP16 / BF16 (16-bit)** | 3.53 | **64.56** | 2109.58 | 31.4% | 17 | 40 | 60 | 77 | 82 |
| **FP8 / INT8 (8-bit)** | 3.01 | **45.02** | 1059.58 | 47.4% | 27 | 56 | 75 | 88 | 90 |
| **INT4 / AWQ / GPTQ / Q4** | 2.76 | **33.60** | 534.58 | 63.5% | **36** | **61** | **85** | **90** | **91** |

---

## 3. 128K 长上下文显存高频问题直接答案

### 为什么在 128K 上下文下 KV Cache 会成为显存主导？
**直接答案：** 在 128K 上下文 + FP16 KV Cache 配置下，全部 100 个 INT4 模型的 KV Cache 占比中位数高达 **63.5%**（`≤8B` 档位达 **75.7%**、`9B–35B` 达 **64.1%**、`36B–100B` 达 **50.9%**）。将权重从 FP16 量化到 INT4 可把权重显存压缩为原来的 1/4，但 FP16 KV Cache 不会随之缩小——因此中小显存显卡跑 128K 长上下文时，通常需要开启 **FP8 KV Cache**。

### 哪档单卡能在 128K 上下文下覆盖大多数开源大模型？
**直接答案：** 在 128K 上下文 + INT4（并发=1）下，单张 **48 GB 显卡**（[L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/zh/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)）可适配 **61 / 100** 个模型；单张 **80 GB 显卡**（[A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）可适配 **85 / 100** 个模型（含 `36B–100B` 档位 10 个中的 9 个）；单张 **141 GB [H200](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** 可适配 **90 / 100** 个模型（`≤100B` 模型 100% 全覆盖）。

---

## 4. CloudGPU 相关资源

- **在线 GPU 显存计算器（支持中文等 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **计费说明（按分钟计费，1 分钟起，销毁即停止计费，价格见官网）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡（以部署页为准）：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
