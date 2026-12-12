# LoRA 与 QLoRA 微调显存指南：24 GB / 48 GB / 80 GB 显卡选型（2026）

[← 返回中文数据集卡片](./README.zh.md) | [English Version](./LORA-FINETUNING-VRAM-GUIDE.md) | [在线显存计算器（中文）](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

我们是 **CloudGPU 团队**（[cloudgpu.app](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。微调开源大模型比纯推理占用更多 GPU 显存，因为训练阶段除基础模型权重外，还必须保存**梯度、优化器状态和前向激活值**。

**核心估算规则：**
- **QLoRA（4-bit NF4 基础权重 + BF16 LoRA 适配器，开启梯度检查点）：** 基础权重对应数据集的 **INT4/Q4** 权重列（`参数量 × 4 ÷ 8`），外加可训练适配器参数/梯度/优化器状态及激活值。在 `2K–4K` 序列长度（micro-batch = 1–2）下，实用规划预算约为 **4-bit 权重的 1.4×–1.8× + 4–6 GB**。
- **LoRA（BF16/FP16 基础权重 + BF16 LoRA 适配器，开启梯度检查点）：** 基础权重对应 **FP16/BF16** 权重列（`参数量 × 16 ÷ 8`），实用规划预算约为 **16-bit 权重的 1.2×–1.4× + 4–8 GB**。
- **全参数 BF16 微调（AdamW）：** 需同时保存权重、梯度、FP32 主权重与优化器状态（约 **16–18 字节/参数**，即 BF16 权重的 **8×–9×**），不含激活值就很快需要多卡节点。

以下基础权重数字均直接来自公开 **100 模型数据集**（`open_llm_vram_dataset.csv`）。

---

## 1. 8 个热门微调模型：QLoRA vs LoRA 单卡显存选型表

| 模型 | 参数量 | 4-bit 权重 (数据集) | 16-bit 权重 (数据集) | 常见单卡配置：QLoRA (4-bit, 梯度检查点) | 常见配置：LoRA (BF16, 梯度检查点) | 专属显存拆解页 |
|---|---:|---:|---:|---|---|---|
| **Llama 3.1 8B** | 8.03B | 4.01 GB | 16.06 GB | 1× RTX 4090 (24 GB) | 1× RTX 4090 (24 GB) / RTX 5090 (32 GB) | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen3-8B** | 8.20B | 4.10 GB | 16.40 GB | 1× RTX 4090 (24 GB) | 1× RTX 4090 (24 GB) / RTX 5090 (32 GB) | [/vram/qwen3-8b](https://cloudgpu.app/vram/qwen3-8b) |
| **Qwen3-14B** | 14.80B | 7.40 GB | 29.60 GB | 1× RTX 4090 (24 GB) | 1× L40S (48 GB) | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Mistral Small 3.1 24B** | 24.00B | 12.00 GB | 48.00 GB | 1× RTX 4090 (24 GB) / RTX 5090 (32 GB) | 1× A100 80GB / H100 (80 GB) | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Gemma 3 27B** | 27.40B | 13.70 GB | 54.80 GB | 1× RTX 5090 (32 GB) / L40S (48 GB) | 1× A100 80GB / H100 (80 GB) | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Qwen3-32B** | 32.80B | 16.40 GB | 65.60 GB | 1× RTX 5090 (32 GB) / L40S (48 GB) | 1× A100 80GB / H100 (80 GB) | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Llama 3.3 70B** | 70.60B | 35.30 GB | 141.20 GB | 1× L40S (48 GB) / A100 80GB | 2× H100 (160 GB) / 2× H200 (282 GB) | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen2.5-72B** | 72.70B | 36.35 GB | 145.40 GB | 1× L40S (48 GB) / A100 80GB | 2× H100 (160 GB) / 2× H200 (282 GB) | [/vram/qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b) |

*注：实际训练显存取决于序列长度、micro-batch 大小、LoRA 秩（`r`）、目标模块、优化器（paged AdamW 8-bit vs 标准 AdamW）以及是否开启 FlashAttention-2 与梯度检查点。*

---

## 2. 高频微调显存问题直接答案

### 能用单张 48 GB 或 80 GB 显卡微调 Llama 3.3 70B 吗？
**可以，采用 QLoRA（4-bit NF4 + 梯度检查点 + paged 8-bit AdamW）：**
- **4-bit 基础权重：** `35.30 GB`（`70.6B × 4 ÷ 8`）。
- **单张 48 GB（[L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)）：** 仅适合短至中等序列长度（`1K–2K` tokens，micro-batch = 1），余量较紧（约剩 `12.7 GB` 给适配器、激活值与 CUDA 开销）。
- **单张 80 GB（[A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）：** 推荐用于 `4K–8K` 序列长度或更大 micro-batch，避免 OOM。
- **BF16 LoRA：** 仅 16-bit 基础权重就达 `141.20 GB`，需 **2× 80 GB**（配合 FSDP / DeepSpeed ZeRO-3）或 **2× H200（282 GB）**。

### 微调 Qwen3-32B（LoRA / QLoRA）需要什么显卡？
- **QLoRA（4-bit）：** 基础权重 `16.40 GB`，单张 **32 GB RTX 5090** 或 **48 GB [L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)** 即可在 4K 上下文下留有充足激活值余量。
- **BF16 LoRA（16-bit）：** 基础权重 `65.60 GB`，在单张 **80 GB（[A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）** 上剩余约 `14.4 GB`，开启梯度检查点后可完成中等序列长度的 BF16 LoRA 微调。

### 8B 模型（Llama 3.1 8B / Qwen3-8B）做 QLoRA 微调要多少显存？
- **QLoRA（4-bit）：** 基础权重仅 `4.01–4.10 GB`，加上激活值与优化器状态总显存也在 **12–16 GB** 以内，单张 **24 GB [RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)** 即可轻松运行。
- **BF16 LoRA（16-bit）：** 基础权重 `16.06–16.40 GB`，开启梯度检查点后可在单张 **24 GB RTX 4090** 上跑 `2K–4K` 序列，长序列建议选 32 GB RTX 5090。

---

## 3. 在 CloudGPU 查看显卡与计费

CloudGPU 支持**按分钟计费（1 分钟起，销毁即停止计费）**。微调选卡说明见 [/rent-gpu-for-lora-fine-tuning](https://cloudgpu.app/rent-gpu-for-lora-fine-tuning?utm_source=dataset&utm_medium=github&utm_campaign=v4)，实时价格见 [/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)，实时可用库存以 [/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) 为准。

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
