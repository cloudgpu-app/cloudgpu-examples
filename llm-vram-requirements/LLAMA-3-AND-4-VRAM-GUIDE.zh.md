# Llama 3 & Llama 4 全家族显存与 GPU 选型指南（1B–405B 与 MoE Scout/Maverick，2026）

[← 返回数据集 README](./README.zh.md) | [在线 GPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [MoE 显存指南](./MOE-VRAM-GUIDE.zh.md) | [多卡指南](./MULTI-GPU-GUIDE.zh.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app/zh/rent-gpu`）。**Meta Llama 3 & Llama 4** 家族涵盖 **稠密模型（Llama 3.2 1B/3B、Llama 3.1 8B/405B、Llama 3.3 70B）** 与 **混合专家模型（MoE）**（`Llama 4 Scout 17B×16E` 总参数 109B、`Llama 4 Maverick 17B×128E` 总参数 400B）。由于 MoE 推理仍需将**全部总参数**加载到显存中，显卡选型应按总参数量而非激活参数量计算。

以下全部数值直接来自我们的 **100 模型开源权重数据集**（`open_llm_vram_dataset.csv`，单并发，`总显存 = 权重 + KV Cache + 1.0 GB + 5% × 权重`）。

---

## 1. Llama 3 & Llama 4 显存矩阵（8K 与 32K 上下文）

| 模型 | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP16 8K (GB) | 建议 GPU 配置 | 专属显存页 |
|---|---|---|---|---|---|---|---|
| **Llama 3.2 1B Instruct** | **1.90** | **2.65** | 2.55 | 3.30 | 3.85 | 1× 24GB（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | [llama-3-2-1b](https://cloudgpu.app/vram/llama-3-2-1b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.2 3B Instruct** | **3.56** | **6.19** | 5.25 | 7.87 | 8.62 | 1× 24GB（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | [llama-3-2-3b](https://cloudgpu.app/vram/llama-3-2-3b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 8B Instruct** | **6.22** | **9.22** | 10.43 | 13.43 | 18.86 | 1× 24GB（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B Instruct** | **40.56** | **48.06** | 77.63 | 85.13 | 151.76 | 1× 48GB（[L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)，INT4 8K）/ 1× 80GB（[H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)，FP8 8K）/ 1× 141GB（[H200](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)，FP8 32K） | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Scout (17B×16E MoE)** | **59.73** | **64.22** | **116.95** | **121.45** | 231.40 | 1× 80GB（[H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)，INT4）/ 1× 141GB（[H200](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)，FP8） | [llama-4-scout](https://cloudgpu.app/vram/llama-4-scout?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Maverick (17B×128E MoE)** | **212.50** | **217.00** | **422.50** | **427.00** | 842.50 | 2× 141GB（[H200](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)，INT4）/ 4× 141GB（[H200](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)，FP8）/ 4× 192GB（[B200](https://cloudgpu.app/zh/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)，FP8） | [llama-4-maverick](https://cloudgpu.app/vram/llama-4-maverick?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 405B Instruct** | **217.56** | **229.38** | **430.19** | **442.00** | 855.44 | 2× 141GB（[H200](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)，INT4）/ 4× 141GB（[H200](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)，FP8）/ 4× 192GB（[B200](https://cloudgpu.app/zh/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)，FP8） | [llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. 部署与计算器链接

- **在线 GPU 显存计算器（支持 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **计费说明（按分钟计费，1 分钟起，销毁即停止计费）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app/zh/rent-gpu`）维护。*
