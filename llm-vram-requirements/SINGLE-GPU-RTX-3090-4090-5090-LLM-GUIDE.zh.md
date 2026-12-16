# 单卡 RTX 3090 (24GB) vs RTX 4090 (24GB) vs RTX 5090 (32GB) LLM 显存与部署指南：8B–32B 选型（2026）

[← 返回数据集 README](./README.zh.md) | [在线显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [多卡 4090 vs 5090 指南](./MULTI-GPU-CONSUMER-4090-5090-LLM-GUIDE.zh.md) | [单卡适配矩阵 CSV](./open_llm_vram_single_gpu_fit_matrix.csv)

我们是 **CloudGPU 团队**（`https://cloudgpu.app`）。**RTX 3090** 与 **RTX 4090** 均提供 **24 GB 显存**，而 **RTX 5090** 升级至 **32 GB 显存**——多出的 **8 GB** 在 INT4 32K 上下文下额外解锁了 **+15 个开源权重 LLM**（包括 **Qwen3-32B**、**DeepSeek-R1-Distill-Qwen-32B** 与 **Gemma 3 27B IT**）。

下文全部数值均直接来自我们的 **100 模型开源权重数据集**（`open_llm_vram_dataset.csv`，单并发，计算口径：`总显存 = 权重 + KV Cache + 1.0 GB + 权重 × 5%`）。

---

## 1. 100 个开源权重 LLM 在 24GB vs 32GB 单卡上的适配数量

| 单卡档位（显存） | INT4 / AWQ / GPTQ（8K / 32K / 128K） | FP8 / INT8（8K / 32K / 128K） | FP16 / BF16（8K / 32K / 128K） | 核心容量里程碑 |
|---|---|---|---|---|
| **1× RTX 3090 / RTX 4090（24 GB）** | **76 / 61 / 36** | **54 / 49 / 27** | **38 / 35 / 17** | 覆盖 32B INT4 **8K**（`20.22 GB`）与 14B FP8 **32K**（`21.54 GB`） |
| **1× RTX 5090（32 GB）** | **77 / 76 / 45** | **59 / 58 / 39** | **42 / 38 / 26** | 解锁 **32B 与 27B INT4 32K**（`26.22–30.88 GB`，比 24GB 多 **+15 个模型**） |

---

## 2. 热门 8B–32B 模型在 24GB（3090/4090）vs 32GB（5090）上的显存对比

| 模型 | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP16 8K (GB) | 单卡适配结论 | 模型专属显存页 |
|---|---|---|---|---|---|---|---|
| **Llama 3.1 8B Instruct** | **6.22** | **9.22** | **10.43** | **13.43** | **18.86** | 24 GB（3090/4090）可跑 FP16 8K 与 FP8 32K | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | **10.02** | **13.77** | **17.79** | **21.54** | 33.33 | 24 GB（3090/4090）可跑 FP8 32K | [qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-30B-A3B (MoE)** | **17.76** | **20.01** | 33.77 | 36.02 | 65.80 | 24 GB（3090/4090）可跑 INT4 32K | [qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B IT** | **19.26** | **30.88** | 33.64 | 45.27 | 62.41 | 24 GB 仅限 8K；**32K 需 32 GB（RTX 5090）** | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | **20.22** | **26.22** | 37.44 | 43.44 | 71.88 | 24 GB 仅限 8K；**32K 需 32 GB（RTX 5090）** | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-32B** | **20.22** | **26.22** | 37.44 | 43.44 | 71.88 | 24 GB 仅限 8K；**32K 需 32 GB（RTX 5090）** | [deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. 租卡与计算器入口

- **租用 RTX 3090 24GB：** [https://cloudgpu.app/zh/rent-rtx-3090](https://cloudgpu.app/zh/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **租用 RTX 4090 24GB：** [https://cloudgpu.app/zh/rent-rtx-4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **租用 RTX 5090 32GB：** [https://cloudgpu.app/zh/rent-rtx-5090](https://cloudgpu.app/zh/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **在线 GPU 显存计算器（支持 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **计费说明（按分钟计费，1 分钟起，销毁即停止计费）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡库存：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
