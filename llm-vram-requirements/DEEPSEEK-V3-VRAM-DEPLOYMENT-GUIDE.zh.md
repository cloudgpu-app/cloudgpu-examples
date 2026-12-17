# DeepSeek-V3 & DeepSeek-V3.1（671B MoE）与 V2-Lite 显存指南：MLA 与集群选型（2026）

[← 返回数据集 README](./README.zh.md) | [在线 GPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [DeepSeek-R1 全家族指南](./DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.zh.md) | [8× H100 vs H200 vs B200 集群指南](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.zh.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app`）。**DeepSeek-V3** 与 **DeepSeek-V3.1**（`671B` 总参数 MoE）均采用多头潜在注意力（MLA）架构，单并发 KV Cache 在 8K 下仅 **0.54 GB**、128K 下仅 **8.58 GB**。因此两者在 INT4 精度下可部署于 **8× RTX 4090 48GB（384 GB）**（`353.81–361.85 GB`），原生 FP8 可部署于 **8× H200（1,128 GB）**（`706.09–714.13 GB`），FP16/BF16 可部署于 **8× B200（1,536 GB）**（`1,410.64–1,418.68 GB`）。

以下所有数据均直接来自我们的 **100 模型开源权重 LLM 数据集**（`open_llm_vram_dataset.csv`，单并发，`总显存 = 权重 + KV Cache + 1.0 GB + 5% × 权重`）。

---

## 1. DeepSeek-V3 & DeepSeek-V3.1（671B MoE，MLA）显存需求

| 量化精度 | 上下文长度 | 权重 (GB) | KV Cache (GB) | 运行时开销 (GB) | 估算总显存 (GB) | 建议显卡配置 |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4（4-bit）** | 8K | 335.50 | 0.54 | 17.78 | **353.81** | `8× RTX 4090 48GB` / `8× A100 80GB` / `4× H200 141GB` |
| **INT4 / Q4（4-bit）** | 32K | 335.50 | 2.14 | 17.78 | **355.42** | `8× RTX 4090 48GB` / `8× A100 80GB` / `4× H200 141GB` |
| **INT4 / Q4（4-bit）** | 128K | 335.50 | 8.58 | 17.78 | **361.85** | `8× RTX 4090 48GB` / `8× A100 80GB` / `4× H200 141GB` |
| **FP8 / INT8（8-bit）** | 8K | 671.00 | 0.54 | 34.55 | **706.09** | `8× H200 141GB` / `4× B200 192GB` |
| **FP8 / INT8（8-bit）** | 32K | 671.00 | 2.14 | 34.55 | **707.69** | `8× H200 141GB` / `4× B200 192GB` |
| **FP8 / INT8（8-bit）** | 128K | 671.00 | 8.58 | 34.55 | **714.13** | `8× H200 141GB` / `4× B200 192GB` |
| **FP16 / BF16（16-bit）** | 8K | 1,342.00 | 0.54 | 68.10 | **1,410.64** | `8× B200 192GB` |
| **FP16 / BF16（16-bit）** | 32K | 1,342.00 | 2.14 | 68.10 | **1,412.24** | `8× B200 192GB` |
| **FP16 / BF16（16-bit）** | 128K | 1,342.00 | 8.58 | 68.10 | **1,418.68** | `8× B200 192GB` |

- **专属显存详情页：** [deepseek-v3](https://cloudgpu.app/vram/deepseek-v3?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [deepseek-v3-1](https://cloudgpu.app/vram/deepseek-v3-1?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 2. DeepSeek-V2-Lite（15.7B MoE，MLA）单卡显存需求

| 量化精度 | 上下文长度 | 权重 (GB) | KV Cache (GB) | 运行时开销 (GB) | 估算总显存 (GB) | 建议显卡配置 |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4（4-bit）** | 8K / 32K / 128K | 7.85 | 0.24 / 0.95 / 3.80 | 1.39 | **9.48 / 10.19 / 13.04** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **FP8 / INT8（8-bit）** | 8K / 32K / 128K | 15.70 | 0.24 / 0.95 / 3.80 | 1.79 | **17.72 / 18.43 / 21.28** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **FP16 / BF16（16-bit）** | 8K / 32K / 128K | 31.40 | 0.24 / 0.95 / 3.80 | 2.57 | **34.21 / 34.92 / 37.77** | `1× L40S 48GB` / `1× RTX 4090 48GB` |

- **专属显存详情页：** [deepseek-v2-lite](https://cloudgpu.app/vram/deepseek-v2-lite?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 3. 部署与计算器链接

- **租用 H200 / B200 / A100 集群：** [H200 141GB](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 192GB](https://cloudgpu.app/zh/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **租用 RTX 4090 48GB / L40S / RTX 3090：** [RTX 4090 48GB](https://cloudgpu.app/zh/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S 48GB](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 3090](https://cloudgpu.app/zh/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **在线 GPU 显存计算器（支持 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **价格说明（按分钟计费，1 分钟起，销毁即停止计费）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡库存：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*本文档由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
