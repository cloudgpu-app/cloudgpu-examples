# GPT-OSS-120B 与 GPT-OSS-20B 显存指南：精度、上下文与显卡选型（2026）

[← 返回数据集 README](./README.zh.md) | [在线 GPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [MoE 显存指南](./MOE-VRAM-GUIDE.zh.md) | [单卡 80GB A100 vs H100 指南](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.zh.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app`）。**GPT-OSS-120B（116.8B MoE）** 与 **GPT-OSS-20B（21.0B MoE）** 均采用分组查询注意力（GQA）架构，KV Cache 占用紧凑，在扩展至 **128K 长上下文**时显存增量温和。

以下所有数据均直接来自我们的 **100 模型开源权重 LLM 数据集**（`open_llm_vram_dataset.csv`，单并发，`总显存 = 权重 + KV Cache + 1.0 GB + 5% × 权重`）。

---

## 1. GPT-OSS-120B（116.8B MoE）显存需求

| 量化精度 | 上下文长度 | 权重 (GB) | KV Cache (GB) | 运行时开销 (GB) | 估算总显存 (GB) | 建议显卡配置 |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4（4-bit）** | 8K | 58.40 | 0.56 | 3.92 | **62.88** | `1× A100 80GB` / `1× H100 80GB` / `4× RTX 3090` |
| **INT4 / Q4（4-bit）** | 32K | 58.40 | 2.25 | 3.92 | **64.57** | `1× A100 80GB` / `1× H100 80GB` / `4× RTX 3090` |
| **INT4 / Q4（4-bit）** | 128K | 58.40 | 9.00 | 3.92 | **71.32** | `1× A100 80GB` / `1× H100 80GB` / `4× RTX 3090` |
| **FP8 / INT8（8-bit）** | 8K | 116.80 | 0.56 | 6.84 | **124.20** | `1× H200 141GB` / `2× A100 80GB` / `8× RTX 3090` |
| **FP8 / INT8（8-bit）** | 32K | 116.80 | 2.25 | 6.84 | **125.89** | `1× H200 141GB` / `2× A100 80GB` / `8× RTX 3090` |
| **FP8 / INT8（8-bit）** | 128K | 116.80 | 9.00 | 6.84 | **132.64** | `1× H200 141GB` / `2× A100 80GB` / `8× RTX 3090` |
| **FP16 / BF16（16-bit）** | 8K | 233.60 | 0.56 | 12.68 | **246.84** | `4× H100 80GB` / `2× H200 141GB` / `8× RTX 5090` |
| **FP16 / BF16（16-bit）** | 32K | 233.60 | 2.25 | 12.68 | **248.53** | `4× H100 80GB` / `2× H200 141GB` / `8× RTX 5090` |
| **FP16 / BF16（16-bit）** | 128K | 233.60 | 9.00 | 12.68 | **255.28** | `4× H100 80GB` / `2× H200 141GB` / `8× RTX 5090` |

- **专属显存详情页：** [https://cloudgpu.app/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 2. GPT-OSS-20B（21.0B MoE）显存需求

| 量化精度 | 上下文长度 | 权重 (GB) | KV Cache (GB) | 运行时开销 (GB) | 估算总显存 (GB) | 建议显卡配置 |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4（4-bit）** | 8K | 10.50 | 0.38 | 1.52 | **12.40** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **INT4 / Q4（4-bit）** | 32K | 10.50 | 1.50 | 1.52 | **13.53** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **INT4 / Q4（4-bit）** | 128K | 10.50 | 6.00 | 1.52 | **18.02** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **FP8 / INT8（8-bit）** | 8K | 21.00 | 0.38 | 2.05 | **23.43** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **FP8 / INT8（8-bit）** | 32K | 21.00 | 1.50 | 2.05 | **24.55** | `1× RTX 5090 (32GB)` / `1× L40S 48GB` |
| **FP8 / INT8（8-bit）** | 128K | 21.00 | 6.00 | 2.05 | **29.05** | `1× RTX 5090 (32GB)` / `1× L40S 48GB` |
| **FP16 / BF16（16-bit）** | 8K | 42.00 | 0.38 | 3.10 | **45.48** | `1× L40S 48GB` / `1× RTX 4090 48GB` |
| **FP16 / BF16（16-bit）** | 32K | 42.00 | 1.50 | 3.10 | **46.60** | `1× L40S 48GB` / `1× RTX 4090 48GB` |
| **FP16 / BF16（16-bit）** | 128K | 42.00 | 6.00 | 3.10 | **51.10** | `1× A100 80GB` / `4× RTX 3090` |

- **专属显存详情页：** [https://cloudgpu.app/vram/gpt-oss-20b](https://cloudgpu.app/vram/gpt-oss-20b?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 3. 部署与计算器链接

- **租用 RTX 3090 / RTX 4090 / RTX 5090：** [RTX 3090](https://cloudgpu.app/zh/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090](https://cloudgpu.app/zh/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **租用 L40S / A100 / H100 / H200：** [L40S 48GB](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 80GB](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 141GB](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **在线 GPU 显存计算器（支持 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **价格说明（按分钟计费，1 分钟起，销毁即停止计费）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡库存：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*本文档由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
