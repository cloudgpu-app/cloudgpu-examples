# Gemma 3 & Mistral / Mixtral 全家族显存与 GPU 选型指南（4B–141B MoE，2026）

[← 返回数据集 README](./README.zh.md) | [在线 GPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [MoE 显存指南](./MOE-VRAM-GUIDE.zh.md) | [单卡档位选型](./GPU-TIER-SELECTION-GUIDE.zh.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app/zh/rent-gpu`）。**Google Gemma 3**（4B / 12B / 27B）与 **Mistral / Mixtral**（7B / 12B / 24B / 46.7B MoE / 123B / 141B MoE）广泛部署在单卡与 2 卡 GPU 实例上。需要注意：**Gemma 3** 在 32K 上下文下的 KV Cache 占用高于同参数量级的 Mistral 模型，而 **Mixtral 8x7B** 与 **Mixtral 8x22B** 推理时需将全部总参数加载进显存。

以下全部数值直接来自我们的 **100 模型开源权重数据集**（`open_llm_vram_dataset.csv`，单并发，`总显存 = 权重 + KV Cache + 1.0 GB + 5% × 权重`）。

---

## 1. Gemma 3 & Mistral / Mixtral 显存矩阵（8K 与 32K 上下文）

| 模型 | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP16 8K (GB) | 建议 GPU 配置 | 专属显存页 |
|---|---|---|---|---|---|---|---|
| **Gemma 3 4B** | **4.32** | **7.51** | 6.58 | 9.77 | 11.09 | 1× 24GB（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | [gemma-3-4b](https://cloudgpu.app/vram/gemma-3-4b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 12B** | **10.40** | **19.41** | 16.81 | 25.81 | 29.62 | 1× 24GB（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)，INT4）/ 1× 32GB（[RTX 5090](https://cloudgpu.app/zh/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)，FP8 32K） | [gemma-3-12b](https://cloudgpu.app/vram/gemma-3-12b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B IT** | **19.26** | **30.88** | 33.64 | 45.27 | 62.41 | 1× 24GB（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)，INT4 8K）/ 1× 32GB（[RTX 5090](https://cloudgpu.app/zh/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)，INT4 32K）/ 1× 48GB（[L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)，FP8） | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral 7B Instruct v0.3** | **5.81** | **8.81** | 9.61 | 12.61 | 17.23 | 1× 24GB（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | [mistral-7b](https://cloudgpu.app/vram/mistral-7b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral NeMo 12B** | **8.65** | **12.40** | 15.06 | 18.81 | 27.87 | 1× 24GB（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)，INT4/FP8）/ 1× 32GB（[RTX 5090](https://cloudgpu.app/zh/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)，FP16 8K） | [mistral-nemo-12b](https://cloudgpu.app/vram/mistral-nemo-12b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Small 3.1 24B** | **14.85** | **18.60** | 27.45 | 31.20 | 52.65 | 1× 24GB（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)，INT4）/ 1× 32GB（[RTX 5090](https://cloudgpu.app/zh/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)，FP8） | [mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x7B (46.7B MoE)** | **26.52** | **29.52** | 51.04 | 54.04 | 100.07 | 1× 32GB（[RTX 5090](https://cloudgpu.app/zh/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)，INT4）/ 1× 80GB（[H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)，FP8） | [mixtral-8x7b](https://cloudgpu.app/vram/mixtral-8x7b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Large 123B (2411)** | **68.33** | **76.58** | **132.90** | **141.15** | 262.05 | 1× 80GB（[H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)，INT4）/ 1× 141GB（[H200](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)，FP8 8K）/ 1× 192GB（[B200](https://cloudgpu.app/zh/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)，FP8 32K） | [mistral-large-123b](https://cloudgpu.app/vram/mistral-large-123b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x22B (141B MoE)** | **76.78** | **82.03** | **150.80** | **156.05** | 298.85 | 1× 80GB（[H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)，INT4 8K）/ 1× 141GB（[H200](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)，INT4 32K）/ 1× 192GB（[B200](https://cloudgpu.app/zh/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)，FP8） | [mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. 部署与计算器链接

- **在线 GPU 显存计算器（支持 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **计费说明（按分钟计费，1 分钟起，销毁即停止计费）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app/zh/rent-gpu`）维护。*
