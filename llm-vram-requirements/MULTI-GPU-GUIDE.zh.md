# 多卡大模型（LLM）显存规划指南：2卡 / 4卡 / 8卡张量并行（2026）

[← 返回中文数据集卡片](./README.zh.md) | [English Version](./MULTI-GPU-GUIDE.md) | [在线显存计算器（中文）](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

我们是 **CloudGPU 团队**（[cloudgpu.app](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。本指南所有数字均直接来自公开数据集 [`open_llm_vram_multi_gpu.csv`](./open_llm_vram_multi_gpu.csv)（`32K` 上下文、`并发 = 1`、FP16 KV Cache），计算口径与官网 [CloudGPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) 完全一致：

- **权重显存（GB）** = `参数量(B) × 精度位数 ÷ 8`
- **KV Cache（GB）** = 按 Hugging Face 官方 `config.json` 的 GQA / MHA / MLA 架构公式精确计算
- **运行时开销（GB）** = `1.0 GB + 权重的 5%`
- **最少卡数** = 能覆盖 `total_vram_gb` 的最小 2 的幂张量并行配置（`1`、`2`、`4`、`8`，单机 8 卡装不下记为 `>8`）

---

## 热门开源大模型多卡显存矩阵（32K 上下文，并发 = 1）

| 模型 | 精度 | 总显存 (GB) | RTX 4090 (24 GB) | RTX 5090 (32 GB) | L40S (48 GB) | H100 (80 GB) | H200 (141 GB) | B200 (192 GB) | 专属显存拆解页 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **DeepSeek-R1 (671B MoE)** | FP16 / BF16 | **1412.24** | >8 | >8 | >8 | >8 | >8 | **8×** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | FP8 / INT8 | **707.69** | >8 | >8 | >8 | >8 | **8×** | **4×** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | INT4 / Q4 | **355.42** | >8 | >8 | **8×** | **8×** | **4×** | **2×** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Llama 3.1 405B** | FP16 / BF16 | **867.25** | >8 | >8 | >8 | >8 | **8×** | **8×** | [/vram/llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b) |
| **Llama 3.1 405B** | FP8 / INT8 | **442.00** | >8 | >8 | >8 | **8×** | **4×** | **4×** | [/vram/llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b) |
| **Llama 3.1 405B** | INT4 / Q4 | **229.38** | >8 | **8×** | **8×** | **4×** | **2×** | **2×** | [/vram/llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b) |
| **Qwen3-235B-A22B (MoE)** | FP16 / BF16 | **500.38** | >8 | >8 | >8 | **8×** | **4×** | **4×** | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Qwen3-235B-A22B (MoE)** | FP8 / INT8 | **253.62** | >8 | **8×** | **8×** | **4×** | **2×** | **2×** | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Qwen3-235B-A22B (MoE)** | INT4 / Q4 | **130.25** | **8×** | **8×** | **4×** | **2×** | **1×** | **1×** | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **GPT-OSS-120B (MoE)** | FP16 / BF16 | **248.53** | >8 | **8×** | **8×** | **4×** | **2×** | **2×** | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **GPT-OSS-120B (MoE)** | FP8 / INT8 | **125.89** | **8×** | **4×** | **4×** | **2×** | **1×** | **1×** | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **GPT-OSS-120B (MoE)** | INT4 / Q4 | **64.57** | **4×** | **4×** | **2×** | **1×** | **1×** | **1×** | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **Llama 3.3 70B** | FP16 / BF16 | **159.26** | **8×** | **8×** | **4×** | **2×** | **2×** | **1×** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Llama 3.3 70B** | FP8 / INT8 | **85.13** | **4×** | **4×** | **2×** | **2×** | **1×** | **1×** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Llama 3.3 70B** | INT4 / Q4 | **48.06** | **4×** | **2×** | **2×** | **1×** | **1×** | **1×** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen3-32B** | FP16 / BF16 | **77.88** | **4×** | **4×** | **2×** | **1×** | **1×** | **1×** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | FP8 / INT8 | **43.44** | **2×** | **2×** | **1×** | **1×** | **1×** | **1×** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | INT4 / Q4 | **26.22** | **2×** | **1×** | **1×** | **1×** | **1×** | **1×** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |

---

## 高频多卡显存问题直接答案

### 跑满血版 DeepSeek-R1（671B）需要几张卡？
- **原生 FP8（总显存约 707.69 GB，32K 上下文）：** 需要 **8× H200（1,128 GB）** 或 **4× B200（768 GB）**。单机 8× H100（640 GB）显存不足以同时容纳 FP8 权重、KV Cache 与运行时开销。
- **INT4 / Q4（总显存约 355.42 GB）：** 可运行于 **8× L40S（384 GB）**、**8× H100（640 GB）**、**4× H200（564 GB）** 或 **2× B200（384 GB）**。
- **FP16 / BF16（总显存约 1,412.24 GB）：** 需要单机 **8× B200（1,536 GB）**。

### 双卡 RTX 4090（48 GB）或双卡 RTX 5090（64 GB）能跑 Llama 3.3 70B 吗？
- 在 **32K 上下文**下，**Llama 3.3 70B INT4** 需要 **48.06 GB**（权重 `35.30 GB` + KV Cache `10.00 GB` + 开销 `2.76 GB`），略微超出双卡 RTX 4090（48 GB）；如果将上下文降到 **8K**，显存降至 **40.56 GB**，即可稳跑双卡 RTX 4090。
- 在 **双卡 RTX 5090（64 GB）** 上，Llama 3.3 70B INT4 跑 32K 上下文还有约 15.94 GB 余量。
- 若需跑 **FP8（85.13 GB）** 或 **FP16（159.26 GB）**，建议使用 **2× H100（160 GB）**、**1× H200（141 GB，FP8）** 或 **1× B200（192 GB，FP16）**。

### 跑 Qwen3-235B-A22B 需要几张 H100 或 H200？
- **INT4（130.25 GB）：** **1× H200（141 GB）**、**1× B200（192 GB）** 或 **2× H100（160 GB）**。
- **FP8（253.62 GB）：** **4× H100（320 GB）**、**2× H200（282 GB）** 或 **2× B200（384 GB）**。
- **FP16 / BF16（500.38 GB）：** **8× H100（640 GB）**、**4× H200（564 GB）** 或 **4× B200（768 GB）**。

---

## 在 CloudGPU 查看显卡与计费

CloudGPU 支持**按分钟计费（1 分钟起，销毁即停止计费）**。实时价格见 [/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)，实时可用库存以 [/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) 为准：

- [租用 RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [租用 L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [租用 A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [租用 H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- [在线显存计算器（中文）](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
