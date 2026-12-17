# GLM-4.5（355B MoE）与 Kimi K2（1T MoE）显存与集群部署指南（2026）

[← 返回数据集说明（中文）](./README.zh.md) | [在线 GPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [MoE 显存指南](./MOE-VRAM-GUIDE.zh.md) | [8× H100 vs H200 vs B200 集群指南](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.zh.md)

我们是 **CloudGPU 团队**（[https://cloudgpu.app](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。**GLM-4.5（355B MoE，GQA）** 与 **Kimi K2（1T MoE，MLA）** 是两款旗舰级开源权重混合专家（MoE）模型，二者的显存特性差异显著：**GLM-4.5** 在 INT4 精度下 128K 上下文仅需 `233.38 GB`（可跑在 **8× RTX 5090 256 GB** 或 **4× A100 80GB** 上），FP8 精度下 128K 需 `419.75 GB`（适配 **8× A100/H100 640 GB**）；而 **Kimi K2** 采用多头潜在注意力（MLA），128K 上下文的 KV Cache 仅占 **8.58 GB**，INT4 精度总显存 `534.58 GB`（适配 **8× A100/H100 640 GB**），FP8 精度总显存 `1,059.58 GB`（适配 **8× H200 1,128 GB**）。

以下数值全部直接来自 **100 模型开源权重显存数据集**（`open_llm_vram_dataset.csv`，单并发，计算公式与官网计算器一致：`总显存 = 模型权重 + KV Cache + 1.0 GB + 权重 × 5%`）。

---

## 1. GLM-4.5（355B MoE）显存需求表

| 精度 | 上下文 | 权重 (GB) | KV Cache (GB) | 开销 (GB) | 总显存 (GB) | 推荐 GPU 配置 |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4（4-bit）** | 8K | 177.50 | 2.88 | 9.88 | **190.25** | `1× B200 192GB` / `8× RTX 3090` / `4× A100 80GB` |
| **INT4 / Q4（4-bit）** | 32K | 177.50 | 11.50 | 9.88 | **198.88** | `8× RTX 5090` / `4× A100 80GB` / `2× H200 141GB` |
| **INT4 / Q4（4-bit）** | 128K | 177.50 | 46.00 | 9.88 | **233.38** | `8× RTX 5090` / `4× A100 80GB` / `2× H200 141GB` |
| **FP8 / INT8（8-bit）** | 8K | 355.00 | 2.88 | 18.75 | **376.62** | `8× RTX 4090 48GB` / `8× A100 80GB` / `4× H200 141GB` |
| **FP8 / INT8（8-bit）** | 32K | 355.00 | 11.50 | 18.75 | **385.25** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **FP8 / INT8（8-bit）** | 128K | 355.00 | 46.00 | 18.75 | **419.75** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **FP16 / BF16（16-bit）** | 8K | 710.00 | 2.88 | 36.50 | **749.38** | `8× H200 141GB` / `4× B200 192GB` |
| **FP16 / BF16（16-bit）** | 32K | 710.00 | 11.50 | 36.50 | **758.00** | `8× H200 141GB` / `4× B200 192GB` |
| **FP16 / BF16（16-bit）** | 128K | 710.00 | 46.00 | 36.50 | **792.50** | `8× H200 141GB` / `8× B200 192GB` |

- **模型专属显存页：** [https://cloudgpu.app/vram/glm-4-5](https://cloudgpu.app/vram/glm-4-5?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 2. Kimi K2（1T MoE，MLA）显存需求表

| 精度 | 上下文 | 权重 (GB) | KV Cache (GB) | 开销 (GB) | 总显存 (GB) | 推荐 GPU 配置 |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4（4-bit）** | 8K | 500.00 | 0.54 | 26.00 | **526.54** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **INT4 / Q4（4-bit）** | 32K | 500.00 | 2.14 | 26.00 | **528.14** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **INT4 / Q4（4-bit）** | 128K | 500.00 | 8.58 | 26.00 | **534.58** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **FP8 / INT8（8-bit）** | 8K | 1,000.00 | 0.54 | 51.00 | **1,051.54** | `8× H200 141GB` / `8× B200 192GB` |
| **FP8 / INT8（8-bit）** | 32K | 1,000.00 | 2.14 | 51.00 | **1,053.14** | `8× H200 141GB` / `8× B200 192GB` |
| **FP8 / INT8（8-bit）** | 128K | 1,000.00 | 8.58 | 51.00 | **1,059.58** | `8× H200 141GB` / `8× B200 192GB` |
| **FP16 / BF16（16-bit）** | 8K | 2,000.00 | 0.54 | 101.00 | **2,101.54** | 多节点（`2× 8× H200` / `2× 8× B200`） |
| **FP16 / BF16（16-bit）** | 32K | 2,000.00 | 2.14 | 101.00 | **2,103.14** | 多节点（`2× 8× H200` / `2× 8× B200`） |
| **FP16 / BF16（16-bit）** | 128K | 2,000.00 | 8.58 | 101.00 | **2,109.58** | 多节点（`2× 8× H200` / `2× 8× B200`） |

- **模型专属显存页：** [https://cloudgpu.app/vram/kimi-k2](https://cloudgpu.app/vram/kimi-k2?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 3. 部署与计算器入口

- **租用 A100 / H100 / H200 / B200 集群：** [A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 80GB](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 141GB](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 192GB](https://cloudgpu.app/zh/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **租用多卡 RTX 4090 48GB / RTX 5090：** [RTX 4090 48GB](https://cloudgpu.app/zh/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090](https://cloudgpu.app/zh/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **在线 GPU 显存计算器（6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **计费说明（按分钟计费，1 分钟起，销毁即停止计费，价格见官网）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡（以部署页为准）：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
