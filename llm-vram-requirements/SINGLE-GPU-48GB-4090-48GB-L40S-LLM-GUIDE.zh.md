# 单卡 48GB GPU LLM 显存与部署指南：RTX 4090 48GB vs L40S 48GB（32B FP8 与 70B INT4 选型，2026）

[← 返回数据集 README](./README.zh.md) | [在线显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [单卡 3090 vs 4090 vs 5090 指南](./SINGLE-GPU-RTX-3090-4090-5090-LLM-GUIDE.zh.md) | [单卡 80GB A100 vs H100 指南](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.zh.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app`）。单张 **48 GB GPU**——无论是 **RTX 4090 48GB** 还是 **L40S 48GB**——都是单卡运行 **27B–32B 模型 FP8 32K 上下文**（`36.02–45.27 GB`）与 **70B–72B 模型 INT4 8K 上下文**（`40.56–41.67 GB`）的入门主力档位。

下文全部数值均直接来自我们的 **100 模型开源权重数据集**（`open_llm_vram_dataset.csv`，单并发，计算口径：`总显存 = 权重 + KV Cache + 1.0 GB + 权重 × 5%`）。

---

## 1. 100 个开源权重 LLM 在 1× 48GB GPU 上的适配数量

| 精度 | 8K 上下文（≤ 48 GB） | 32K 上下文（≤ 48 GB） | 128K 上下文（≤ 48 GB） | 相比 1× 32GB RTX 5090 增量（8K / 32K） |
|---|---|---|---|---|
| **INT4 / AWQ / GPTQ（4-bit）** | **85 / 100** | **77 / 100** | **61 / 100** | +8 个模型 / +1 个模型 |
| **FP8 / INT8（8-bit）** | **76 / 100** | **75 / 100** | **56 / 100** | **+17 个模型 / +17 个模型** |
| **FP16 / BF16（16-bit）** | **54 / 100** | **52 / 100** | **40 / 100** | +12 个模型 / +14 个模型 |

---

## 2. 1× 48GB GPU 解锁的代表性 27B–72B 模型

| 模型 | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | 单卡 48GB 适配结论 | 模型专属显存页 |
|---|---|---|---|---|---|---|
| **Gemma 3 27B IT** | **19.26** | **30.88** | **33.64** | **45.27** | 1× 48GB 可跑 **FP8 至 32K** | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-30B-A3B (MoE)** | **17.76** | **20.01** | **33.77** | **36.02** | 1× 48GB 可跑 **FP8 至 32K**（余量 ~12 GB） | [qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | **20.22** | **26.22** | **37.44** | **43.44** | 1× 48GB 可跑 **FP8 至 32K** | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-32B** | **20.22** | **26.22** | **37.44** | **43.44** | 1× 48GB 可跑 **FP8 至 32K** | [deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B Instruct** | **40.56** | 48.06 | 77.63 | 85.13 | 1× 48GB 可跑 **INT4 8K**（32K 需 80GB 或 FP8 KV） | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B-Instruct** | **41.67** | 49.17 | 79.84 | 87.34 | 1× 48GB 可跑 **INT4 8K**（32K 需 80GB 或 FP8 KV） | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. 租卡与计算器入口

- **租用 RTX 4090 48GB：** [https://cloudgpu.app/zh/rent-rtx-4090-48gb](https://cloudgpu.app/zh/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **租用 L40S 48GB：** [https://cloudgpu.app/zh/rent-l40s](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **在线 GPU 显存计算器（支持 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **计费说明（按分钟计费，1 分钟起，销毁即停止计费）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡库存：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
