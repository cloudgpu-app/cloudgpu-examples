# FP8 与 FP16 KV Cache 显存节省基准（100 个开源 LLM，2026）

[← 返回中文 README](./README.zh.md) | [在线 GPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [多并发与 Batch Size 显存](./BATCH-CONCURRENCY-VRAM-SCALING-GUIDE.zh.md) | [KV Cache / FP8 KV 指南](./KV-CACHE-VRAM-GUIDE.zh.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app`）。将 KV Cache 从 **FP16** 量化为 **FP8**（在 vLLM / SGLang 中启用 `--kv-cache-dtype fp8`）可在不改变模型权重的前提下将 KV Cache 显存占用直接降低 **50%**。在我们 **100 个开源权重 LLM 数据集**的 **4 并发（concurrency = 4）** 实算中，开启 FP8 KV Cache 最多可在单张 **80GB GPU（128K FP8）** 上额外解锁 **+21 个模型**，在单张 **24GB GPU（32K INT4）** 上额外解锁 **+20 个模型**。

以下统计全部直接来自 `open_llm_vram_concurrency_summary.csv`（36 行：6 档单卡 × 3 精度 × 2 上下文长度，由 `open_llm_vram_concurrency_fp8kv.csv` 聚合计算）。

---

## 1. 开启 FP8 KV Cache 后单卡额外解锁的模型数量（`concurrency = 4`）

| 单卡显存档位 | 32K INT4（FP16 KV → FP8 KV） | 32K FP8（FP16 KV → FP8 KV） | 128K FP8（FP16 KV → FP8 KV） | 租用 GPU |
|---|---|---|---|---|
| **24 GB（RTX 4090）** | 36 → **56**（**+20**） | 27 → **39**（**+12**） | 6 → **16**（**+10**） | [rent-rtx-4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **32 GB（RTX 5090）** | 45 → **62**（**+17**） | 39 → **50**（**+11**） | 8 → **21**（**+13**） | [rent-rtx-5090](https://cloudgpu.app/zh/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **48 GB（L40S）** | 61 → **76**（**+15**） | 56 → **61**（**+5**） | 19 → **36**（**+17**） | [rent-l40s](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **80 GB（H100 / A100）** | 85 → **88**（**+3**） | 75 → **77**（**+2**） | 36 → **57**（**+21**） | [rent-h100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [rent-a100-80gb](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **141 GB（H200）** | 90 → **91**（**+1**） | 88 → **88**（+0） | 60 → **75**（**+15**） | [rent-h200](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **192 GB（B200）** | 91 → **91**（+0） | 90 → **90**（+0） | 72 → **87**（**+15**） | [rent-b200](https://cloudgpu.app/zh/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. FP8 KV Cache 收益最大的两类场景

- **消费级 24–32 GB 单卡跑 32K 上下文：** 在 `concurrency=4, 32K INT4` 下，FP8 KV 分别在 **24 GB 解锁 +20 个模型**、**32 GB 解锁 +17 个模型**，让原本只能单并发运行的配置直接在同卡上支持 4 并发。
- **数据中心 80–192 GB 单卡跑 128K 长上下文：** 在 `concurrency=4, 128K FP8` 下，KV Cache 成为显存主导项；FP8 KV 分别在 **80 GB 解锁 +21 个模型**、**141 GB 解锁 +15 个**、**192 GB 解锁 +15 个**。

---

## 3. 估算自定义负载并部署

- **在线 GPU 显存计算器（支持中文等 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **价格与计费（按分钟计费，1 分钟起，销毁即停止计费，价格见官网）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
