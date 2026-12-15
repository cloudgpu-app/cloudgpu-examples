# 单卡 80GB GPU 大模型指南：A100 80GB vs H100 80GB 显存与模型容量（2026）

[← 返回数据集 README](./README.zh.md) | [在线 GPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [H100 vs H200 vs B200](./DATACENTER-GPU-H100-H200-B200-GUIDE.zh.md) | [单卡档位选型](./GPU-TIER-SELECTION-GUIDE.zh.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app/zh/rent-gpu`）。**NVIDIA A100 80GB** 与 **NVIDIA H100 80GB** 均配备 **80 GB HBM 显存**，因此单卡可容纳的模型上限完全相同。两者在实际部署中的核心差异在于精度支持：**H100 80GB** 具备原生 **FP8 Tensor Core**（适合在 vLLM / SGLang 中运行 FP8 权重与 FP8 KV Cache），而 **A100 80GB** 通常搭配 **INT4（AWQ/GPTQ/GGUF）** 或 **BF16/FP16** 使用。

以下全部数值直接来自我们的 **100 模型开源权重数据集**（`open_llm_vram_dataset.csv`，单并发，`总显存 = 权重 + KV Cache + 1.0 GB + 5% × 权重`）。

---

## 1. 100 个开源权重 LLM 中，有多少可放进单卡 80GB GPU？

| 精度 | 8K 上下文（≤ 80 GB） | 32K 上下文（≤ 80 GB） | 128K 上下文（≤ 80 GB） | 常见显卡选择 |
|---|---|---|---|---|
| **INT4 / AWQ / GPTQ（4-bit）** | **90 / 100** | **89 / 100** | **85 / 100** | [A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) 或 [H100 80GB](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **FP8 / INT8（8-bit）** | **83 / 100** | **77 / 100** | **75 / 100** | [H100 80GB](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)（原生 FP8） |
| **FP16 / BF16（16-bit）** | **75 / 100** | **73 / 100** | **60 / 100** | [A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) 或 [H100 80GB](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. 代表性 27B–141B 模型在单卡 80GB GPU 上的显存占用

| 模型 | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP16 8K (GB) | 单卡 80GB 适配说明 | 专属显存页 |
|---|---|---|---|---|---|---|---|
| **Gemma 3 27B IT** | **19.26** | **30.88** | **33.64** | **45.27** | **62.41** | 支持 FP16 8K、FP8 32K、INT4 32K | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | **20.22** | **26.22** | **37.44** | **43.44** | **71.88** | 支持 FP16 8K、FP8 32K、INT4 32K | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x7B (46.7B MoE)** | **26.52** | **29.52** | **51.04** | **54.04** | 100.07 | 支持 FP8 32K 与 INT4 32K | [mixtral-8x7b](https://cloudgpu.app/vram/mixtral-8x7b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B Instruct** | **40.56** | **48.06** | **77.63** | 85.13 | 151.76 | 支持 FP8 8K 与 INT4 32K（FP8 32K 需 141GB H200 或 2× 80GB） | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B-Instruct** | **41.67** | **49.17** | **79.84** | 87.34 | 156.17 | 支持 FP8 8K（余量紧凑）与 INT4 32K | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Llama-70B** | **40.56** | **48.06** | **77.63** | 85.13 | 151.76 | 支持 FP8 8K 与 INT4 32K | [deepseek-r1-distill-llama-70b](https://cloudgpu.app/vram/deepseek-r1-distill-llama-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Scout (17B×16E MoE)** | **59.73** | **64.22** | 116.95 | 121.45 | 231.40 | 支持 INT4 8K 与 INT4 32K | [llama-4-scout](https://cloudgpu.app/vram/llama-4-scout?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Large 123B (2411)** | **68.33** | **76.58** | 132.90 | 141.15 | 262.05 | 支持 INT4 8K 与 INT4 32K | [mistral-large-123b](https://cloudgpu.app/vram/mistral-large-123b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x22B (141B MoE)** | **76.78** | 82.03 | 150.80 | 156.05 | 298.85 | 支持 INT4 8K（32K 需 141GB H200 或 2× 80GB） | [mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. 部署与计算器链接

- **租用 A100 80GB：** [https://cloudgpu.app/zh/rent-a100-80gb](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **租用 H100 80GB：** [https://cloudgpu.app/zh/rent-h100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **在线 GPU 显存计算器（支持 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **计费说明（按分钟计费，1 分钟起，销毁即停止计费）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app/zh/rent-gpu`）维护。*
