# 单卡 GPU 显存档位模型覆盖汇总：24 GB 至 192 GB（100 个开源权重 LLM，2026）

[← 返回数据集中文总览](./README.zh.md) | [在线 GPU 显存计算器（中文）](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [上下文显存增长汇总（8K→128K）](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.zh.md) | [English Version](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app`）。单张 **24 GB、32 GB、48 GB、80 GB、141 GB 或 192 GB 显卡** 分别能运行多少个主流开源权重 LLM？每档单卡最高能承载多大参数量的模型？基于我们的 **100 个开源权重模型数据集**（`open_llm_vram_dataset.csv`），我们生成了 9 行衍生覆盖汇总表（[`open_llm_vram_gpu_tier_coverage_summary.csv`](./open_llm_vram_gpu_tier_coverage_summary.csv) / [`.jsonl`](./open_llm_vram_gpu_tier_coverage_summary.jsonl)），覆盖 **8K、32K、128K** 上下文长度 × **FP16、FP8、INT4** 精度（`concurrency=1`，FP16 KV Cache，统一口径：`总显存 = 权重 + KV Cache + 1.0 GB + 5% × 权重`）。

---

## 1. 六档单卡显存模型覆盖率总览（100 个模型，并发 = 1）

| 上下文 | 精度 | 24 GB ([4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[3090](https://cloudgpu.app/zh/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 32 GB ([5090](https://cloudgpu.app/zh/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 48 GB ([L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[4090 48GB](https://cloudgpu.app/zh/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 80 GB ([A100](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 141 GB ([H200](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 192 GB ([B200](https://cloudgpu.app/zh/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
|---|---|---:|---:|---:|---:|---:|---:|
| **8K** | **FP16** | 38 (最高 10.3B) | 42 (最高 14.0B) | 54 (最高 21.0B) | 75 (最高 34.8B) | 77 (最高 46.7B) | 85 (最高 78.0B) |
| **8K** | **FP8** | 54 (最高 21.0B) | 59 (最高 24.0B) | 76 (最高 41.9B) | 83 (最高 72.7B) | 89 (最高 123.0B) | 90 (最高 141.0B) |
| **8K** | **INT4** | **76** (最高 41.9B) | **77** (最高 46.7B) | **85** (最高 78.0B) | **90** (最高 141.0B) | **91** (最高 235.0B) | **92** (最高 355.0B) |
| **32K** | **FP16** | 35 (最高 9.4B) | 38 (最高 12.2B) | 52 (最高 21.0B) | 73 (最高 33.7B) | 77 (最高 46.7B) | 85 (最高 78.0B) |
| **32K** | **FP8** | 49 (最高 15.9B) | 58 (最高 24.0B) | 75 (最高 34.8B) | 77 (最高 46.7B) | 88 (最高 116.8B) | 90 (最高 141.0B) |
| **32K** | **INT4** | **61** (最高 32.0B) | **76** (最高 46.7B) | **77** (最高 46.7B) | **89** (最高 123.0B) | **91** (最高 235.0B) | **91** (最高 235.0B) |
| **128K** | **FP16** | 17 (最高 8.0B) | 26 (最高 9.4B) | 40 (最高 15.9B) | 60 (最高 32.0B) | 77 (最高 46.7B) | 82 (最高 70.6B) |
| **128K** | **FP8** | 27 (最高 15.7B) | 39 (最高 21.0B) | 56 (最高 32.0B) | 75 (最高 46.7B) | 88 (最高 116.8B) | 90 (最高 141.0B) |
| **128K** | **INT4** | **36** (最高 21.0B) | **45** (最高 32.0B) | **61** (最高 46.7B) | **85** (最高 116.8B) | **90** (最高 141.0B) | **91** (最高 235.0B) |

---

## 2. 单卡选型高频问题直接答案

### 24 GB、32 GB 和 48 GB 单卡分别能跑多少主流开源大模型？
**直接答案：** 在 **32K 上下文 + INT4**（并发=1）下，单张 **24 GB 显卡**（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/zh/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）可运行 **61 / 100** 个模型（最高 `32.0B`）；升级到 **32 GB**（[RTX 5090](https://cloudgpu.app/zh/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）可覆盖 **76 / 100** 个模型（最高 `46.7B`）；**48 GB 显卡**（[L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/zh/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)）在 32K 下覆盖 **77 / 100**、8K 下覆盖 **85 / 100**（最高 `78.0B`，含 70B 级 INT4 模型）。

### 什么时候需要 80 GB、141 GB 或 192 GB 数据中心显卡？
**直接答案：** 单张 **80 GB 显卡**（[A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）在 8K INT4 下可运行 **90 / 100** 个模型，即使在 **128K INT4** 下也能容纳 **85 / 100** 个模型（最高 `116.8B`）。升级至 **141 GB**（[H200](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)）或 **192 GB**（[B200](https://cloudgpu.app/zh/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)）后，即可单卡运行 `235B`–`355B` INT4 MoE 模型，以及 **FP16** 精度的 `70B+` 模型（B200 在 8K/32K 下最高 `78.0B`，128K 下最高 `70.6B`）。

---

## 3. CloudGPU 相关资源

- **在线 GPU 显存计算器（支持中文等 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **LLM 推理与 vLLM 专属 GPU 租用：** [LLM 推理租卡](https://cloudgpu.app/zh/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [vLLM 部署租卡](https://cloudgpu.app/zh/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **计费说明（按分钟计费，1 分钟起，销毁即停止计费，价格见官网）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡（以部署页为准）：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
