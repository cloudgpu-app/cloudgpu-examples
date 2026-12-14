# 多并发与 Batch Size 开源 LLM 显存扩展指南（2026）

[← 返回中文 README](./README.zh.md) | [在线 GPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache / FP8 KV 指南](./KV-CACHE-VRAM-GUIDE.zh.md) | [OOM 显存排障指南](./VRAM-OOM-TROUBLESHOOTING-GUIDE.zh.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app`）。在推理并发上升时，模型权重显存保持不变，而 **KV Cache 显存随 `并发数 × 上下文长度` 线性增长**。在 32K 上下文下从单并发升至 **4 并发（concurrency = 4）** 时，若不开启 **FP8 KV Cache**（`--kv-cache-dtype fp8`），多个主流模型都会直接跨过单卡显存上限。

以下数据全部直接来自我们的 **100 模型单并发数据集**（`open_llm_vram_dataset.csv`）与 **1,200 行 4 并发 FP16/FP8 KV 数据集**（`open_llm_vram_concurrency_fp8kv.csv`），采用可复现公式：`总显存 = 模型权重 + (单并发 KV Cache × 并发数) + 1.0 GB + 5% × 模型权重`。

---

## 1. 并发 = 1 与并发 = 4 显存对比（FP8 权重，32K 上下文）

| 模型 | 1 并发总显存 (GB) | 4 并发 FP16 KV (GB) | 4 并发 FP8 KV (GB) | FP8 KV 节省显存 | 4 并发 FP8 KV 解锁单卡/多卡档位 | 专属显存页 |
|---|---|---|---|---|---|---|
| **Llama 3.1 8B** | 13.43 | 25.43 (KV: 16.0) | **17.43** (KV: 8.0) | **8.00 GB** | **1× 24GB（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）** | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | 21.54 | 36.54 (KV: 20.0) | **26.54** (KV: 10.0) | **10.00 GB** | **1× 32GB（[RTX 5090](https://cloudgpu.app/zh/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）** | [qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** | 45.27 | 91.77 (KV: 62.0) | **60.77** (KV: 31.0) | **31.00 GB** | **1× 80GB（[H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [A100](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)）** | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | 43.44 | 67.44 (KV: 32.0) | **51.44** (KV: 16.0) | **16.00 GB** | **1× 80GB（[H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [A100](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)）** | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** | 85.13 | 115.13 (KV: 40.0) | **95.13** (KV: 20.0) | **20.00 GB** | **1× 141GB（[H200](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)）** | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B** | 253.62 | 271.25 (KV: 23.5) | **259.50** (KV: 11.75) | **11.75 GB** | **2× 141GB（[H200](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)）/ 2× 192GB（[B200](https://cloudgpu.app/zh/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)）** | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MLA)** | 707.69 | 714.13 (KV: 8.58) | **709.84** (KV: 4.29) | **4.29 GB** | **8× 141GB（[H200](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)）/ 4× 192GB（[B200](https://cloudgpu.app/zh/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)）** | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. 生产并发场景的关键架构结论

- **FP8 KV Cache 将并发显存压力减半：** 在 `concurrency=4, 32K` 下，开启 FP8 KV Cache 可让 **Llama 3.1 8B**、**Qwen3-14B** 与 **Gemma 3 27B** 分别留在单卡 **24 GB**、**32 GB** 与 **80 GB** 档位内，避免因 KV 溢出被迫升级卡型。
- **128K 长上下文下的 MLA 与 GQA 差异（4 并发、FP8 权重）：** **DeepSeek-R1** 采用 MLA（Multi-head Latent Attention），4 并发 128K FP16 KV Cache 仅占 **34.31 GB**（FP8 KV 为 `17.16 GB`）。相比之下，采用 GQA 的稠密模型 **Llama 3.3 70B** 在 4× 128K 下需要 **160.0 GB** FP16 KV（FP8 KV 为 `80.0 GB`），**Gemma 3 27B** 则需要 **248.0 GB** FP16 KV（FP8 KV 为 `124.0 GB`）。

---

## 3. 计算自定义并发显存并部署

- **在线 GPU 显存计算器（支持中文等 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **价格与计费（按分钟计费，1 分钟起，销毁即停止计费，价格见官网）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
