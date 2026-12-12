# 小参数模型（1B–14B）24 GB / 32 GB 单卡高并发显存指南（2026）

[← 返回中文数据集卡片](./README.zh.md) | [English Version](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.md) | [在线显存计算器（中文）](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

我们是 **CloudGPU 团队**（[cloudgpu.app](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。1B–14B 小参数开源模型的权重非常轻（INT4 仅 0.5–7.4 GB），因此很容易在**多并发长上下文**部署时低估显存需求。在 **32K–128K 上下文、4 并发**下，KV Cache 往往是模型权重的 **5 倍到 30 倍**。

以下所有数字均直接来自公开的 **100 模型开源数据集**（`open_llm_vram_concurrency_fp8kv.csv`），计算口径与官网 [CloudGPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) 完全一致（`总显存 = 权重 + KV Cache + 1 GB + 权重的 5%`）。

---

## 1. 10 个小参数模型（1B–14B）并发 = 4 显存矩阵（INT4 权重，FP16 vs FP8 KV）

| 小参数模型 | 参数量 | INT4 权重 (GB) | 32K FP16 KV 总显存 | 32K FP8 KV 总显存 | 128K FP16 KV 总显存 | 128K FP8 KV 总显存 | 专属显存拆解页 |
|---|---:|---:|---:|---:|---:|---:|---|
| **Qwen3-14B** | 14.8B | 7.40 | 28.77 GB | **18.77 GB** | 88.77 GB | 48.77 GB | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Phi-4 Reasoning (14B)** | 14.66B | 7.33 | 33.70 GB | **21.20 GB** | 108.70 GB | 58.70 GB | [/vram/phi-4-reasoning](https://cloudgpu.app/vram/phi-4-reasoning) |
| **Gemma 3 12B** | 12.2B | 6.10 | 55.41 GB | 31.41 GB | 199.41 GB | 103.41 GB | [/vram/gemma-3-12b](https://cloudgpu.app/vram/gemma-3-12b) |
| **Qwen3-8B** | 8.2B | 4.10 | **23.30 GB** | **14.30 GB** | 77.30 GB | 41.30 GB | [/vram/qwen3-8b](https://cloudgpu.app/vram/qwen3-8b) |
| **Llama 3.1 8B Instruct** | 8.03B | 4.01 | **21.22 GB** | **13.22 GB** | 69.22 GB | 37.22 GB | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen 2.5 7B Instruct** | 7.6B | 3.80 | **11.99 GB** | **8.49 GB** | 32.99 GB | **18.99 GB** | [/vram/qwen2-5-7b](https://cloudgpu.app/vram/qwen2-5-7b) |
| **Gemma 3 4B** | 4.3B | 2.15 | **20.26 GB** | **11.76 GB** | 71.26 GB | 37.26 GB | [/vram/gemma-3-4b](https://cloudgpu.app/vram/gemma-3-4b) |
| **Qwen3-4B** | 4.0B | 2.00 | **21.10 GB** | **12.10 GB** | 75.10 GB | 39.10 GB | [/vram/qwen3-4b](https://cloudgpu.app/vram/qwen3-4b) |
| **Llama 3.2 3B Instruct** | 3.21B | 1.60 | **16.69 GB** | **9.69 GB** | 58.69 GB | 30.69 GB | [/vram/llama-3-2-3b](https://cloudgpu.app/vram/llama-3-2-3b) |
| **Gemma 3 1B Instruct** | 1.0B | 0.50 | **4.78 GB** | **3.15 GB** | **14.53 GB** | **8.03 GB** | [/vram/gemma-3-1b](https://cloudgpu.app/vram/gemma-3-1b) |

*加粗数值表示可装进单张 **24 GB 显卡**（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。*

---

## 2. 高频小模型高并发问题直接答案

### 单张 24 GB 显卡（RTX 4090）能扛住 Qwen3-14B 或 Phi-4 Reasoning 的 32K 4 并发吗？
**直接答案：** 可以——只要在 vLLM / SGLang 中开启 **FP8 KV Cache**（`--kv-cache-dtype fp8`）并配合 **INT4 权重**：
- **Qwen3-14B（32K，并发 = 4）：** 总显存从 **28.77 GB**（FP16 KV）降至 **18.77 GB**（FP8 KV），可稳跑单张 24 GB RTX 4090。
- **Phi-4 Reasoning 14B（32K，并发 = 4）：** 总显存从 **33.70 GB**（FP16 KV）降至 **21.20 GB**（FP8 KV），同样装进单张 24 GB 显卡。

### 哪个 7B–8B 模型能在单张 24 GB 显卡上跑 128K 4 并发？
**直接答案：** **Qwen 2.5 7B Instruct**（INT4 权重 + FP8 KV）在 **128K 4 并发**下仅需 **18.99 GB**，可单卡直跑 24 GB RTX 4090。相比之下，**Llama 3.1 8B（37.22 GB）** 和 **Qwen3-8B（41.30 GB）** 即使开启 FP8 KV，在 128K 4 并发下仍需要 **48 GB 显卡**（[L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。

### 为什么 Gemma 3 12B 在高并发下比 Qwen3-14B 更吃显存？
**直接答案：** 虽然 **Gemma 3 12B** 的 INT4 权重更小（**6.10 GB** vs Qwen3-14B 的 **7.40 GB**），但其单 Token KV Cache 更大。在 **32K 4 并发**下，Gemma 3 12B 需要 **55.41 GB**（FP16 KV）或 **31.41 GB**（FP8 KV，适合单张 32 GB RTX 5090），而 Qwen3-14B 仅需 **28.77 GB** / **18.77 GB**。

---

## 3. 在 CloudGPU 查看显卡与计费

CloudGPU 支持**按分钟计费（1 分钟起，销毁即停止计费）**。实时价格见 [/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)，实时可用库存以 [/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) 为准。

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
