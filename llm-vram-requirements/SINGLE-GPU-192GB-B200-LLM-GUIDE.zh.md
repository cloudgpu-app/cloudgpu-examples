# 单卡 192GB B200 GPU 大模型指南：FP16 70B 与 FP8 123B–141B 长上下文容量（2026）

[← 返回数据集 README](./README.zh.md) | [在线 GPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [单卡 141GB H200 指南](./SINGLE-GPU-141GB-H200-LLM-GUIDE.zh.md) | [H100 vs H200 vs B200](./DATACENTER-GPU-H100-H200-B200-GUIDE.zh.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app/zh/rent-gpu`）。单张 **NVIDIA B200 192GB** 配备 **192 GB HBM3e 显存**，可在**单卡（1× GPU）**上直接部署 **70B–72B 全量 FP16/BF16 32K 上下文模型**、**Mistral Large 123B 与 Mixtral 8x22B（141B MoE）FP8 128K 长上下文模型** 以及 **Qwen3-235B-A22B INT4 128K 模型**，无需多卡张量并行。

以下全部数值直接来自我们的 **100 模型开源权重数据集**（`open_llm_vram_dataset.csv`，单并发，`总显存 = 权重 + KV Cache + 1.0 GB + 5% × 权重`）。

---

## 1. 100 个开源权重 LLM 中，有多少可放进单卡 192GB B200？

| 精度 | 8K 上下文（≤ 192 GB） | 32K 上下文（≤ 192 GB） | 128K 上下文（≤ 192 GB） | 相比单卡 141GB H200（32K）增量 |
|---|---|---|---|---|
| **INT4 / AWQ / GPTQ（4-bit）** | **92 / 100** | **91 / 100** | **91 / 100** | +0 个模型（8K/128K 各 +1） |
| **FP8 / INT8（8-bit）** | **90 / 100** | **90 / 100** | **90 / 100** | +2 个模型 |
| **FP16 / BF16（16-bit）** | **85 / 100** | **85 / 100** | **82 / 100** | +8 个模型 |

---

## 2. 单卡 192GB B200 解锁的代表性 70B–235B 模型

| 模型 | INT4 128K (GB) | FP8 32K (GB) | FP8 128K (GB) | FP16 8K (GB) | FP16 32K (GB) | 单卡 192GB B200 适配说明 | 专属显存页 |
|---|---|---|---|---|---|---|---|
| **Llama 3.3 70B Instruct** | **78.06** | **85.13** | **115.13** | **151.76** | **159.26** | 单卡 B200 支持全量 FP16 至 32K 及 FP8 128K | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B-Instruct** | **79.17** | **87.34** | **117.34** | **156.17** | **163.67** | 单卡 B200 支持全量 FP16 至 32K 及 FP8 128K | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Scout (17B×16E MoE)** | **82.22** | **121.45** | **139.45** | 231.40 | 235.90 | 单卡 B200 支持 FP8 128K 且预留约 52 GB 余量 | [llama-4-scout](https://cloudgpu.app/vram/llama-4-scout?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Large 123B (2411)** | **109.58** | **141.15** | **174.15** | 262.05 | 270.30 | 单卡 B200 支持 FP8 最高至 128K | [mistral-large-123b](https://cloudgpu.app/vram/mistral-large-123b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x22B (141B MoE)** | **103.03** | **156.05** | **177.05** | 298.85 | 304.10 | 单卡 B200 支持 FP8 最高至 128K | [mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | **147.88** | 253.62 | 271.25 | 495.97 | 500.38 | 单卡 B200 支持 INT4 最高至 128K（FP8 可选 2× B200） | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. 部署与计算器链接

- **租用 B200 192GB：** [https://cloudgpu.app/zh/rent-b200](https://cloudgpu.app/zh/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **在线 GPU 显存计算器（支持 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **计费说明（按分钟计费，1 分钟起，销毁即停止计费）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app/zh/rent-gpu`）维护。*
