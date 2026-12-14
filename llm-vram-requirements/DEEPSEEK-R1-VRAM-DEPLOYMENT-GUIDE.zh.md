# DeepSeek-R1 全家族显存与 GPU 部署指南（1.5B–671B，2026）

[← 返回中文 README](./README.zh.md) | [在线 GPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [推理模型显存指南](./REASONING-LLM-VRAM-GUIDE.zh.md) | [旗舰模型显存对比](./FLAGSHIP-LLM-VRAM-COMPARISON.zh.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app`）。**DeepSeek-R1** 家族覆盖 **1.5B** 至 **671B MoE**（`DeepSeek-R1` 与 `DeepSeek-R1-0528`）。其中 671B 旗舰版采用 **MLA（Multi-head Latent Attention）**，32K 上下文相比 8K 仅增加约 1.6 GB KV Cache；而 7B–70B 稠密蒸馏版（Distill）采用 GQA，可在单张消费级或数据中心 GPU 上运行。

以下数据全部直接来自我们的 **100 模型开源数据集**（`open_llm_vram_dataset.csv`，单并发，`总显存 = 模型权重 + KV Cache + 1.0 GB + 5% × 模型权重`）。

---

## 1. DeepSeek-R1 与 Distill 系列显存矩阵（8K 与 32K 上下文）

| 模型 | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP16 8K (GB) | 推荐 GPU 配置 | 专属显存页 |
|---|---|---|---|---|---|---|---|
| **DeepSeek-R1-Distill-Qwen-1.5B** | **2.01** | **2.66** | 2.79 | 3.45 | 4.37 | 1× 24GB（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | [deepseek-r1-distill-qwen-1-5b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-1-5b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-7B** | **5.43** | **6.74** | 9.42 | 10.73 | 17.40 | 1× 24GB（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | [deepseek-r1-distill-qwen-7b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-7b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Llama-8B** | **6.20** | **9.20** | 10.40 | 13.40 | 18.80 | 1× 24GB（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | [deepseek-r1-distill-llama-8b](https://cloudgpu.app/vram/deepseek-r1-distill-llama-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-14B** | **10.27** | **14.77** | 18.04 | 22.54 | 33.58 | 1× 24GB（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | [deepseek-r1-distill-qwen-14b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-32B** | **20.22** | **26.22** | 37.44 | 43.44 | 71.88 | 1× 32GB（[RTX 5090](https://cloudgpu.app/zh/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)，INT4）/ 1× 48GB（[L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)，FP8） | [deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Llama-70B** | **40.56** | **48.06** | 77.63 | 85.13 | 151.76 | 1× 48GB（[L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)，INT4 8K）/ 1× 80GB（[H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)，FP8 8K） | [deepseek-r1-distill-llama-70b](https://cloudgpu.app/vram/deepseek-r1-distill-llama-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 / R1-0528 (671B MoE)** | **353.81** | **355.42** | **706.09** | **707.69** | 1410.64 | 8× 80GB（[H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)，INT4）/ 8× 141GB（[H200](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)，FP8）/ 4× 192GB（[B200](https://cloudgpu.app/zh/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)，FP8） | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. 在线计算与部署链接

- **在线 GPU 显存计算器（支持中文等 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **价格与计费（按分钟计费，1 分钟起，销毁即停止计费，价格见官网）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
