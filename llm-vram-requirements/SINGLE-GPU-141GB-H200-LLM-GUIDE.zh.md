# 单卡 141GB H200 GPU 大模型指南：70B–235B 显存与长上下文容量（2026）

[← 返回数据集 README](./README.zh.md) | [在线 GPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [单卡 80GB GPU 指南](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.zh.md) | [H100 vs H200 vs B200](./DATACENTER-GPU-H100-H200-B200-GUIDE.zh.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app/zh/rent-gpu`）。单张 **NVIDIA H200 141GB** 配备 **141 GB HBM3e 显存** 与原生 **FP8 Tensor Core**，可在**单卡（1× GPU）**上直接运行 **70B–72B FP8 128K 长上下文模型**、**109B–123B FP8 模型** 以及 **Qwen3-235B-A22B INT4 模型**，无需多卡张量并行通信开销。

以下全部数值直接来自我们的 **100 模型开源权重数据集**（`open_llm_vram_dataset.csv`，单并发，`总显存 = 权重 + KV Cache + 1.0 GB + 5% × 权重`）。

---

## 1. 100 个开源权重 LLM 中，有多少可放进单卡 141GB H200？

| 精度 | 8K 上下文（≤ 141 GB） | 32K 上下文（≤ 141 GB） | 128K 上下文（≤ 141 GB） | 相比单卡 80GB（128K）增量 |
|---|---|---|---|---|
| **INT4 / AWQ / GPTQ（4-bit）** | **91 / 100** | **91 / 100** | **90 / 100** | +5 个模型 |
| **FP8 / INT8（8-bit）** | **89 / 100** | **88 / 100** | **88 / 100** | +13 个模型 |
| **FP16 / BF16（16-bit）** | **77 / 100** | **77 / 100** | **77 / 100** | +17 个模型 |

---

## 2. 单卡 141GB H200 解锁的代表性 70B–235B 模型

| 模型 | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP8 128K (GB) | 单卡 141GB H200 适配说明 | 专属显存页 |
|---|---|---|---|---|---|---|---|
| **Llama 3.3 70B Instruct** | **40.56** | **48.06** | **77.63** | **85.13** | **115.13** | 单卡 H200 支持 FP8 最高至 128K | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B-Instruct** | **41.67** | **49.17** | **79.84** | **87.34** | **117.34** | 单卡 H200 支持 FP8 最高至 128K | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Scout (17B×16E MoE)** | **59.73** | **64.22** | **116.95** | **121.45** | **139.45** | 单卡 H200 支持 FP8 最高至 128K（余量紧凑） | [llama-4-scout](https://cloudgpu.app/vram/llama-4-scout?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Large 123B (2411)** | **68.33** | **76.58** | **132.90** | 141.15 | 174.15 | 单卡 H200 支持 FP8 8K 与 INT4 32K（FP8 32K 可选 1× 192GB B200） | [mistral-large-123b](https://cloudgpu.app/vram/mistral-large-123b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x22B (141B MoE)** | **76.78** | **82.03** | 150.80 | 156.05 | 177.05 | 单卡 H200 支持 INT4 8K 与 32K（FP8 可选 1× 192GB B200） | [mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | **125.84** | **130.25** | 249.22 | 253.62 | 271.25 | 单卡 H200 支持 INT4 8K 与 32K（FP8 可选 2× H200） | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. 部署与计算器链接

- **租用 H200 141GB：** [https://cloudgpu.app/zh/rent-h200](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **在线 GPU 显存计算器（支持 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **计费说明（按分钟计费，1 分钟起，销毁即停止计费）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app/zh/rent-gpu`）维护。*
