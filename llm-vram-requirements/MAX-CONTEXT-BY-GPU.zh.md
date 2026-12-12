# 单卡最大上下文长度与并发容量指南（24 GB – 192 GB GPU，2026）

[← 返回中文数据集卡片](./README.zh.md) | [English Version](./MAX-CONTEXT-BY-GPU.md) | [在线显存计算器（中文）](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

我们是 **CloudGPU 团队**（[cloudgpu.app](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。以下所有数字均直接来自公开数据集 [`open_llm_vram_max_context_by_gpu.csv`](./open_llm_vram_max_context_by_gpu.csv)（同时提供 `.jsonl` / `.parquet`），与官网 [CloudGPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) 采用同一公开公式：

- **基础显存（Base VRAM）** = `weights_gb + overhead_gb`，其中 `weights_gb = params_b × bits / 8`，`overhead_gb = 1.0 + 0.05 × weights_gb`。
- **剩余 KV 预算（Remaining KV Budget）** = `gpu_vram_gb − base_vram_gb`。
- **最大总 KV Token 数**（上下文长度 × 并发序列数）= `floor((remaining_gb × 1024³) / kv_bytes_per_token)`。

---

## 1. 单卡最大上下文 Token 预算（FP16 KV Cache vs FP8 KV Cache）

> 表中数值表示扣除模型权重与运行时开销后，单张 GPU 可容纳的 **KV Cache 总 Token 预算**（上下文 × 并发数）。`0` 表示仅权重 + 开销就已超出该显卡显存。

| 模型 | 精度 | 基础显存 (GB) | 24 GB (RTX 4090) FP16 KV | 32 GB (RTX 5090) FP16 KV | 48 GB (L40S) FP16 KV / FP8 KV | 80 GB (H100 / A100) FP16 KV / FP8 KV | 141 GB (H200) FP16 KV | 192 GB (B200) FP16 KV | 专属显存拆解页 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Llama 3.3 70B Instruct | INT4 (4-bit) | 38.06 | 0 | 0 | 32,571 / 65,142 | 137,428 / 274,857 | 337,313 | 504,430 | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| Llama 3.3 70B Instruct | FP8/INT8 (8-bit) | 75.13 | 0 | 0 | 0 / 0 | 15,958 / 31,916 | 215,842 | 382,959 | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| Qwen3-32B | INT4 (4-bit) | 18.22 | 23,674 | 56,442 | 121,978 / 243,957 | 253,050 / 506,101 | 502,906 | 711,802 | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| Qwen3-32B | FP8/INT8 (8-bit) | 35.44 | 0 | 0 | 51,445 / 102,891 | 182,517 / 365,035 | 432,373 | 641,269 | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| Qwen3-32B | FP16/BF16 (16-bit) | 69.88 | 0 | 0 | 0 / 0 | 41,451 / 82,903 | 291,307 | 500,203 | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| Gemma 3 27B IT | INT4 (4-bit) | 15.39 | 18,202 | 35,114 | 68,939 / 137,879 | 136,589 / 273,179 | 265,547 | 373,364 | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| Mistral Small 3.1 24B | INT4 (4-bit) | 13.60 | 68,157 | 120,586 | 225,443 / 450,887 | 435,159 / 870,318 | 834,928 | 1,169,162 | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| Llama 3.1 8B Instruct | FP16/BF16 (16-bit) | 17.86 | 50,298 | 115,834 | 246,906 / 493,813 | 509,050 / 1,018,101 | 1,008,762 | 1,426,554 | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| gpt-oss-120b (MoE) | INT4 (4-bit) | 62.32 | 0 | 0 | 0 / 0 | 257,483 / 514,967 | 1,145,860 | 1,888,601 | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| gpt-oss-120b (MoE) | FP8/INT8 (8-bit) | 123.64 | 0 | 0 | 0 / 0 | 0 / 0 | 252,823 | 995,564 | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |

---

## 2. 高频长上下文与并发问题直接答案

### Llama 3.3 70B 在单张 48 GB L40S 与单张 80 GB H100 上最大能跑多少上下文？
- **单张 48 GB [L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)（INT4）：** 基础显存 **38.06 GB**，剩余 `9.94 GB` 给 KV Cache。在 FP16 KV（`327,680` 字节/token）下最大 **32,571 tokens**（略低于 32,768）；开启 **FP8 KV Cache** 后翻倍至 **65,142 tokens**（可同时跑 2 路 32K 并发）。
- **单张 80 GB [H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)（INT4）：** 剩余 `41.94 GB`，FP16 KV 最大 **137,428 tokens**（完整覆盖 128K 单并发），FP8 KV 最大 **274,857 tokens**（约 8 路 32K 并发）。
- **FP8/INT8 权重：** 基础显存 **75.13 GB**，单张 80 GB 卡仅剩 **15,958 tokens**（FP16 KV）或 **31,916 tokens**（FP8 KV）；长上下文 8-bit 建议上单张 141 GB H200（**215,842 tokens** FP16 KV）或 2× 80 GB。

### Qwen3-32B（INT4）能在 24 GB RTX 4090 上跑满 32K 上下文吗？
- **FP16 KV 下不行：** Qwen3-32B INT4 基础显存 **18.22 GB**，在 24 GB [RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) 上仅剩 `5.78 GB`，FP16 KV 上限为 **23,674 tokens**。
- **两种解决方案：** 在 24 GB 卡上开启 **FP8 KV Cache**（上限提升至 **47,349 tokens**），或升级到 32 GB RTX 5090（FP16 KV **56,442 tokens**）或 48 GB [L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)（FP16 KV **121,978 tokens**）。

### gpt-oss-120b（INT4）在单张 80 GB H100 与单张 141 GB H200 上能扛几路 32K 并发？
- 由于 `gpt-oss-120b` 的 KV Cache 非常紧凑（FP16 KV 仅 `73,728` 字节/token），INT4 基础显存 `62.32 GB`：
  - **1× 80 GB H100：** FP16 KV **257,483 tokens**（约 7 路 32K 并发），FP8 KV **514,967 tokens**（约 15 路 32K 并发）。
  - **1× 141 GB H200：** FP16 KV **1,145,860 tokens**（约 34 路 32K 并发）。
  - **1× 192 GB B200：** FP16 KV **1,888,601 tokens**（约 57 路 32K 并发）。

---

## 3. 在 CloudGPU 查看显卡与计费

CloudGPU 支持**按分钟计费（1 分钟起，销毁即停止计费）**。实时价格见 [/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)，实时可用库存以 [/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) 为准。

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
