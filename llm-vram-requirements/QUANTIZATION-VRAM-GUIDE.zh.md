# 开源大模型量化显存指南：FP16 vs INT8 vs INT4（2026）

[← 返回中文数据集卡片](./README.zh.md) | [English Version](./QUANTIZATION-VRAM-GUIDE.md) | [在线显存计算器（中文）](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

我们是 **CloudGPU 团队**（[cloudgpu.app](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。本指南基于公开的 **100 模型开源数据集**（`open_llm_vram_dataset.csv`），汇总权重量化（**FP16/BF16 16-bit** vs **FP8/INT8 8-bit** vs **INT4/AWQ/GPTQ/Q4 4-bit**）如何降低 GPU 显存占用，并改变 24 GB / 48 GB / 80 GB 单卡可部署模型的范围。

---

## 1. 为什么 INT4 量化不能把总显存减少 75%？

本指南所有数字均采用官网 [CloudGPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) 的统一公式：

$$\text{总显存 (GB)} = \underbrace{\frac{\text{参数量} \times \text{位宽}}{8}}_{\text{模型权重}} + \text{KV Cache} + \underbrace{1.0 + 0.05 \times \text{权重}}_{\text{运行时开销}}$$

- **模型权重**随位宽线性缩放（INT8 = FP16 的 50%；INT4 = FP16 的 25%）。
- **KV Cache**在仅量化权重时**保持不变**（取决于模型架构、上下文长度、并发数与 KV 精度）。
- **运行时开销**（`1.0 GB + 权重的 5%`）随权重缩小，但保留 `1.0 GB` 基础下限。

因此，在 32K/128K 等长上下文场景下，KV Cache 占比越高，从 FP16 降到 INT4 的总显存节省比例就越低于 75%。

---

## 2. 100 个开源模型在 24 GB / 48 GB / 80 GB 单卡的可运行数量（32K 上下文，并发 = 1）

| 量化精度 | 可装入 ≤ 24 GB ([RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 可装入 ≤ 48 GB ([L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 可装入 ≤ 80 GB ([A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
|---|---:|---:|---:|
| **FP16 / BF16 (16-bit)** | 35 / 100 | 52 / 100 | 73 / 100 |
| **FP8 / INT8 (8-bit)** | 49 / 100 (+14) | 75 / 100 (+23) | 77 / 100 (+4) |
| **INT4 / AWQ / GPTQ / Q4 (4-bit)** | 61 / 100 (+26 vs FP16) | 77 / 100 (+25 vs FP16) | 89 / 100 (+16 vs FP16) |

---

## 3. 10 个主流开源大模型 FP16 vs INT8 vs INT4 显存对比（32K 上下文，并发 = 1）

| 模型 | 参数量 | FP16 / BF16 (GB) | FP8 / INT8 (GB) | INT4 / AWQ / Q4 (GB) | KV Cache (32K) | FP16 → INT4 节省显存 | 专属显存拆解页 |
|---|---:|---:|---:|---:|---:|---:|---|
| **DeepSeek-R1** | 671.0B | 1,412.24 | 707.69 | 355.42 | 2.14 GB | 1,056.82 GB (74.8%) | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Llama 3.1 405B Instruct** | 405.0B | 867.25 | 442.00 | 229.38 | 15.75 GB | 637.87 GB (73.6%) | [/vram/llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b) |
| **Qwen3-235B-A22B (MoE)** | 235.0B | 500.38 | 253.62 | 130.25 | 5.88 GB | 370.13 GB (74.0%) | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **GPT-OSS-120B (MoE)** | 116.8B | 248.53 | 125.89 | 64.57 | 2.25 GB | 183.96 GB (74.0%) | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **Llama 3.3 70B Instruct** | 70.6B | 159.26 | 85.13 | 48.06 | 10.00 GB | 111.20 GB (69.8%) | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen3-32B** | 32.8B | 77.88 | 43.44 | 26.22 | 8.00 GB | 51.66 GB (66.3%) | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Gemma 3 27B IT** | 27.4B | 74.04 | 45.27 | 30.88 | 15.50 GB | 43.16 GB (58.3%) | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Mistral Small 3.1 24B** | 24.0B | 56.40 | 31.20 | 18.60 | 5.00 GB | 37.80 GB (67.0%) | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Qwen3-14B** | 14.8B | 37.08 | 21.54 | 13.77 | 5.00 GB | 23.31 GB (62.9%) | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Llama 3.1 8B Instruct** | 8.03B | 21.86 | 13.43 | 9.22 | 4.00 GB | 12.64 GB (57.8%) | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |

---

## 4. 高频量化显存问题直接答案

### Llama 3.3 70B INT4 能用单张 48 GB 显卡跑吗？
**8K 上下文可以（40.56 GB）；32K 上下文会超出 48 GB 约 0.06 GB（48.06 GB）。**
- **8K 拆解：** 35.30 GB 权重 + 2.50 GB KV Cache + 2.76 GB 开销 = **40.56 GB**，可装入单张 48 GB [L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) 并留有 7.44 GB 余量。
- **32K 拆解：** 35.30 GB 权重 + 10.00 GB KV Cache + 2.76 GB 开销 = **48.06 GB**，需开启 FP8 KV Cache、略微下调上下文上限，或改用单张 80 GB [A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) 或 2× 48 GB。

### Qwen3-32B INT4 或 Gemma 3 27B INT4 能装进单张 24 GB RTX 4090 吗？
**8K 上下文都可以；32K 上下文都不行，均需 32 GB RTX 5090 或 48 GB L40S。**
- **Qwen3-32B INT4：** 8K 需 **20.22 GB**（可装单张 24 GB [RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）；32K 需 **26.22 GB**（需 32 GB RTX 5090 或 48 GB L40S）。
- **Gemma 3 27B IT INT4：** 8K 需 **19.26 GB**（可装单张 24 GB RTX 4090）；32K 需 **30.88 GB**（需 32 GB RTX 5090 或 48 GB L40S）。

### 哪个 100B+ 开源模型能在 INT4 下装进单张 80 GB 显卡？
**GPT-OSS-120B（116.8B MoE）在 INT4 @ 32K 下仅需 64.57 GB**（权重 58.40 GB + KV Cache 2.25 GB + 开销 3.92 GB），可轻松装入单张 80 GB [A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) 或 [H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)（余量 15.43 GB）；而 FP16 同口径需 **248.53 GB**（需多卡）。

---

## 5. 在 CloudGPU 查看显卡与计费

CloudGPU 支持**按分钟计费（1 分钟起，销毁即停止计费）**。实时价格见 [/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)，实时可用库存以 [/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) 为准。

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
