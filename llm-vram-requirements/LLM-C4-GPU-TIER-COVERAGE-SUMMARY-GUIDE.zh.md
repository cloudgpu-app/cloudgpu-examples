# 并发=4 单卡显存档位覆盖汇总：FP16 KV vs FP8 KV（100 个开源权重 LLM，2026）

[← 返回数据集中文总览](./README.zh.md) | [在线 GPU 显存计算器（中文）](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [单卡档位覆盖汇总（并发=1）](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.zh.md) | [English Version](./LLM-C4-GPU-TIER-COVERAGE-SUMMARY-GUIDE.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app`）。在 **32K 和 128K** 上下文长度下，单张 **24 GB、32 GB、48 GB、80 GB、141 GB 或 192 GB 显卡**能同时支撑 **4 个并发用户（`concurrency=4`）**运行多少个开源权重 LLM？开启 **FP8 KV Cache** 又能多解锁多少模型？基于我们的 **1,200 行并发数据集**（`open_llm_vram_concurrency_fp8kv.csv`），我们生成了 12 行衍生覆盖汇总表（[`open_llm_vram_c4_gpu_tier_coverage_summary.csv`](./open_llm_vram_c4_gpu_tier_coverage_summary.csv) / [`.jsonl`](./open_llm_vram_c4_gpu_tier_coverage_summary.jsonl)），覆盖 **32K 与 128K** × **FP16、FP8、INT4** 权重 × **FP16 vs FP8 KV Cache**（统一口径：`总显存 = 权重 + KV Cache + 1.0 GB + 5% × 权重`）。

---

## 1. 并发=4 单卡显存模型覆盖率总览（100 个模型，FP16 KV vs FP8 KV）

| 上下文 | 权重精度 | KV Cache | 24 GB ([4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[3090](https://cloudgpu.app/zh/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 32 GB ([5090](https://cloudgpu.app/zh/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 48 GB ([L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[4090 48GB](https://cloudgpu.app/zh/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 80 GB ([A100](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 141 GB ([H200](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 192 GB ([B200](https://cloudgpu.app/zh/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **32K** | FP16 | FP16 | 17 | 26 | 40 | 60 | 77 | 82 |
| **32K** | FP16 | **FP8** | 25 | 34 | 49 | 62 | 77 | 85 |
| **32K** | FP8 | FP16 | 27 | 39 | 56 | 75 | 88 | 90 |
| **32K** | FP8 | **FP8** | 39 | 50 | 61 | 77 | 88 | 90 |
| **32K** | INT4 | FP16 | 36 | 45 | 61 | 85 | 90 | 91 |
| **32K** | INT4 | **FP8** | **56** | **62** | **76** | **88** | **91** | **91** |
| **128K** | FP16 | FP16 | 5 | 6 | 16 | 28 | 56 | 61 |
| **128K** | FP16 | **FP8** | 6 | 15 | 27 | 43 | 73 | 76 |
| **128K** | FP8 | FP16 | 6 | 8 | 19 | 36 | 60 | 72 |
| **128K** | FP8 | **FP8** | 16 | 21 | 36 | 57 | 75 | 87 |
| **128K** | INT4 | FP16 | 7 | 11 | 19 | 39 | 63 | 75 |
| **128K** | INT4 | **FP8** | **18** | **25** | **43** | **62** | **88** | **90** |

---

## 2. 并发=4 单卡选型高频问题直接答案

### 24 GB 和 48 GB 单卡在 4 并发下分别能跑多少模型？
**直接答案：** 在 **32K 上下文 + INT4** 下，开启 **FP8 KV Cache**（vLLM / SGLang 参数 `--kv-cache-dtype fp8`）可将单张 **24 GB 显卡**（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）的适配数从 **36 → 56 / 100**（`+20 个模型`），将单张 **48 GB 显卡**（[L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/zh/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)）从 **61 → 76 / 100**（`+15 个模型`）。在 **128K 上下文 + INT4** 下，FP8 KV Cache 可让 48 GB 单卡适配数翻倍以上（从 **19 → 43 / 100**）。

### 哪档单卡能稳定支撑大多数开源模型的 4 并发 128K 长上下文？
**直接答案：** 在 **128K 上下文（`concurrency=4`）+ INT4 权重 + FP8 KV Cache** 配置下，单张 **80 GB 显卡**（[A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）可适配 **62 / 100** 个模型（FP16 KV 仅 39 个）；单张 **141 GB [H200](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** 可适配 **88 / 100** 个模型（FP16 KV 为 63 个）；单张 **192 GB [B200](https://cloudgpu.app/zh/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** 可达 **90 / 100** 个模型。

---

## 3. CloudGPU 相关资源

- **在线 GPU 显存计算器（支持中文等 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **LLM 推理与 vLLM 专属 GPU 租用：** [LLM 推理租卡](https://cloudgpu.app/zh/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [vLLM 部署租卡](https://cloudgpu.app/zh/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **计费说明（按分钟计费，1 分钟起，销毁即停止计费，价格见官网）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡（以部署页为准）：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
