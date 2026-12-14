# L40S (48GB) 开源大模型显存选型指南（2026）

[← 返回数据集 README（中文）](./README.zh.md) | [在线 GPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [24GB vs 32GB 单卡选型（中文）](./CONSUMER-GPU-24GB-32GB-LLM-GUIDE.zh.md) | [H100 vs H200 vs B200（中文）](./DATACENTER-GPU-H100-H200-B200-GUIDE.zh.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app`）。单张 **48 GB（[L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)）** 位于 24–32 GB 消费级显卡与 80 GB 数据中心显卡之间，可在单卡上覆盖 **85/100** 个 8K INT4 模型与 **75/100** 个 32K FP8 模型。

以下全部数据均直接来自我们的 **100 模型开源显存数据集**（`open_llm_vram_dataset.csv`）与 **单卡档位适配汇总表**（`open_llm_vram_gpu_fit_summary.csv`，并发 = 1），统一采用可复现公式：`总显存 = 模型权重 + KV Cache + 1.0 GB + 5% × 模型权重`。

---

## 1. 48GB (L40S) 单卡 100 模型覆盖率

| 精度 | 8K 上下文 | 32K 上下文 | 128K 上下文 |
|---|---|---|---|
| **INT4 / AWQ / Q4 (4-bit)** | **85 / 100** | **77 / 100** | **61 / 100** |
| **FP8 / INT8 (8-bit)** | **76 / 100** | **75 / 100** | 56 / 100 |
| **FP16 / BF16 (16-bit)** | 54 / 100 | 52 / 100 | 40 / 100 |

---

## 2. 单张 48GB (L40S) 上的 27B–72B 代表模型

| 模型 | 精度 | 8K 上下文 (GB) | 32K 上下文 (GB) | 1× L40S (48GB) 适配情况 | 模型显存专页 |
|---|---|---|---|---|---|
| **Gemma 3 27B** | FP8 / INT8 | **33.64** | **45.27** | **适配（8K 与 32K）** | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | FP8 / INT8 | **37.44** | **43.44** | **适配（8K 与 32K）** | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-32B** | FP8 / INT8 | **37.44** | **43.44** | **适配（8K 与 32K）** | [deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** | INT4 / Q4 | **40.56** | 48.06（需 FP8 KV） | **适配（8K；32K 需开启 FP8 KV）** | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B** | INT4 / Q4 | **41.67** | 49.17（需 FP8 KV） | **适配（8K；32K 需开启 FP8 KV）** | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

- **48GB 运行 70B INT4 32K 技巧**：在 vLLM 中开启 `--kv-cache-dtype fp8` 可将 32K KV Cache 显存减半，从而让 **Llama 3.3 70B INT4** 与 **Qwen2.5-72B INT4** 稳定落入 48 GB 以内。

---

## 3. 部署 L40S 或核对自定义负载

- **在线 GPU 显存计算器（支持中文等 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **租用 L40S (48GB)：** [https://cloudgpu.app/zh/rent-l40s](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **计费说明（按分钟计费，1 分钟起，销毁即停止计费，实时价格见官网）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
