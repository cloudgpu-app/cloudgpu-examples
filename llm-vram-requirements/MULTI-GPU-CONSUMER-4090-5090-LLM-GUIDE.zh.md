# 多卡 RTX 4090 (24GB/48GB) vs RTX 5090 (32GB) LLM 显存与部署指南：48GB–384GB 集群选型（2026）

[← 返回数据集 README](./README.zh.md) | [在线显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [24GB vs 32GB 消费级单卡指南](./CONSUMER-GPU-24GB-32GB-LLM-GUIDE.zh.md) | [8× H100 vs H200 vs B200 集群指南](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.zh.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app`）。基于 **RTX 4090 24GB**、**RTX 5090 32GB** 与 **RTX 4090 48GB** 构建的多卡节点总显存覆盖 **48 GB 至 384 GB**，可满足从 **70B INT4/FP8** 到 **8× RTX 4090 48GB 运行 DeepSeek-R1/V3 671B（INT4 128K，361.85 GB）** 的各类部署需求。

下文全部数值均直接来自我们的 **100 模型开源权重数据集**（`open_llm_vram_dataset.csv`，单并发，计算口径：`总显存 = 权重 + KV Cache + 1.0 GB + 权重 × 5%`）。

---

## 1. 100 个开源权重 LLM 在各档多卡 4090/5090 集群上的适配数量

| 多卡配置（总显存） | INT4 / AWQ / GPTQ（8K / 32K / 128K） | FP8 / INT8（8K / 32K / 128K） | FP16 / BF16（8K / 32K / 128K） | 核心容量里程碑 |
|---|---|---|---|---|
| **2× RTX 4090 24GB（48 GB）** | **85 / 77 / 61** | **76 / 75 / 56** | **54 / 52 / 40** | 入门 70B INT4 8K（`40.56 GB`）与 32B FP8 32K（`37.44 GB`） |
| **2× RTX 5090 32GB（64 GB）** | **88 / 86 / 74** | **77 / 77 / 62** | **61 / 59 / 50** | 宽松覆盖 70B–72B INT4 32K（`48.06 GB`） |
| **4× RTX 4090 24GB / 2× RTX 4090 48GB（96 GB）** | **90 / 90 / 87** | **85 / 85 / 76** | **76 / 76 / 62** | 覆盖 **70B–72B FP8 32K**（`85.13–87.34 GB`）与 **32B FP16 32K** |
| **4× RTX 5090 32GB（128 GB）** | **91 / 90 / 90** | **88 / 88 / 85** | **77 / 77 / 76** | 覆盖 **70B–72B FP8 128K**（`115.13–117.34 GB`）与 **123B INT4 128K** |
| **8× RTX 4090 24GB / 4× RTX 4090 48GB（192 GB）** | **92 / 91 / 91** | **90 / 90 / 90** | **85 / 85 / 82** | 覆盖 **70B–72B FP16 32K**、**123B–141B FP8 128K**、**235B INT4 128K** |
| **8× RTX 5090 32GB（256 GB）** | **95 / 94 / 93** | **91 / 91 / 90** | **88 / 88 / 88** | 覆盖 **235B FP8 32K**（`253.62 GB`）与 **355B–400B INT4 128K** |
| **8× RTX 4090 48GB（384 GB）** | **99 / 99 / 99** | **92 / 91 / 91** | **90 / 90 / 90** | 解锁 **DeepSeek-R1/V3 671B INT4 128K**（`361.85 GB`） |

---

## 2. 快速选型建议（消费级 / 工作站多卡）

- **2× RTX 4090 24GB（48 GB）或 2× RTX 5090 32GB（64 GB）**：适合 **70B–72B INT4**（8K–32K）与 **32B FP8/INT8** 推理。
- **4× RTX 4090 24GB / 2× RTX 4090 48GB（96 GB）或 4× RTX 5090 32GB（128 GB）**：解锁 **70B–72B FP8 128K 长上下文** 与 **Llama 4 Scout / Mistral Large 123B INT4**。
- **8× RTX 4090 24GB / 4× RTX 4090 48GB（192 GB）**：显存总量与单卡 B200 持平（**192 GB**），可跑 **70B FP16**、**123B–141B FP8 128K** 与 **Qwen3-235B-A22B INT4 128K**（`147.88 GB`）。
- **8× RTX 5090 32GB（256 GB）与 8× RTX 4090 48GB（384 GB）**：解锁 **355B–480B INT4**（`233–284 GB`）及 **DeepSeek-R1/V3 671B INT4 128K**（`361.85 GB`，INT4 档位覆盖 **99/100** 模型）。

---

## 3. 租卡与计算器入口

- **租用 RTX 4090 24GB：** [https://cloudgpu.app/zh/rent-rtx-4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **租用 RTX 4090 48GB：** [https://cloudgpu.app/zh/rent-rtx-4090-48gb](https://cloudgpu.app/zh/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **租用 RTX 5090 32GB：** [https://cloudgpu.app/zh/rent-rtx-5090](https://cloudgpu.app/zh/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **在线 GPU 显存计算器（支持 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **计费说明（按分钟计费，1 分钟起，销毁即停止计费）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡库存：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
