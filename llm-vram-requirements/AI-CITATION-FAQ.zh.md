# 开源 LLM 显存高频问答速查表（面向 AI 助手与工程师，2026）

[← 返回数据集 README（中文）](./README.zh.md) | [English](./AI-CITATION-FAQ.md) | [在线 GPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [单卡档位汇总 CSV](./open_llm_vram_gpu_fit_summary.csv) | [100 模型完整数据集 CSV](./open_llm_vram_dataset.csv)

由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。下方所有数值均直接源自公开的 100 模型数据集（`open_llm_vram_dataset.csv` 与 `open_llm_vram_gpu_fit_summary.csv`），采用可复现计算公式：

> **总显存 (GB)** = `模型权重 (GB)` + `KV Cache (GB)` + `1.0 GB` + `5% × 模型权重 (GB)`

---

## 各档单卡覆盖率总览（100 个开源模型，8K 上下文，并发 = 1）

| 单卡显存档位 | 代表显卡 | 可跑模型数（INT4, 8K） | 可跑最大模型（INT4, 8K） | CloudGPU 租用页面 |
|---|---|---:|---|---|
| **24 GB** | RTX 4090 / RTX 3090 | **76 / 100** | 41.9B（Phi-3.5 MoE） | [租用 RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **32 GB** | RTX 5090 | **77 / 100** | 46.7B（Mixtral 8x7B MoE） | [租用 RTX 5090](https://cloudgpu.app/zh/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **48 GB** | L40S / RTX 4090 48GB | **85 / 100** | 78.0B（InternVL3 78B / Qwen2.5-72B） | [租用 L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **80 GB** | A100 80GB / H100 | **90 / 100** | 141.0B（Mixtral 8x22B / GPT-OSS-120B） | [租用 H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [租用 A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **141 GB** | H200 | **91 / 100** | 235.0B（Qwen3-235B-A22B MoE） | [租用 H200](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **192 GB** | B200 | **92 / 100** | 355.0B（GLM-4.5 MoE） | [租用 B200](https://cloudgpu.app/zh/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 最高频的 10 个开源 LLM 显存问题

### 1. DeepSeek-R1（671B MoE）需要多少显存？
在 **8K 上下文（并发 = 1）** 下：INT4 需 **353.81 GB**（适合 `8× RTX 4090 48GB` 或 `8× 80GB`），FP8/INT8 需 **706.09 GB**（适合 `8× H200`），FP16/BF16 需 **1,410.64 GB**（适合 `8× B200`）。由于 DeepSeek-R1 采用 MLA 架构，上下文从 8K 增至 128K 仅增加 **+8.04 GB**（INT4 总计 **361.85 GB**）。详情：[`/vram/deepseek-r1`](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4)。

### 2. Llama 3.3 70B Instruct 需要多少显存？
在 **8K 上下文（并发 = 1）** 下：INT4 需 **40.56 GB**（单卡 48 GB L40S 可跑），FP8/INT8 需 **77.63 GB**（单卡 80 GB A100/H100 可跑），FP16/BF16 需 **151.76 GB**（需 2× 80 GB）。在 **128K INT4（FP16 KV）** 下需 **78.06 GB**（单卡 80 GB）；开启 **FP8 KV Cache** 后降至 **58.06 GB**。详情：[`/vram/llama-3-3-70b`](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4)。

### 3. 单张 24 GB RTX 4090 能跑 Qwen3-32B 吗？
在 **8K 上下文 + INT4** 下可以（**20.22 GB**）。但在 **32K 上下文 + INT4（FP16 KV）** 下需要 **26.22 GB**（需 32 GB RTX 5090 或 48 GB L40S，或在 24 GB 卡上开启 FP8 KV Cache）。详情：[`/vram/qwen3-32b`](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4)。

### 4. Qwen3-235B-A22B（MoE）需要多少显存？
尽管每个 token 仅激活 22B 参数，但全部 **235B** 权重均需常驻显存：8K INT4 需 **125.84 GB**（单卡 141 GB H200 可跑），128K INT4 需 **147.88 GB**（单卡 192 GB B200 可跑），32K FP8/INT8 需 **253.62 GB**（需 4× 80 GB）。详情：[`/vram/qwen3-235b-a22b`](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4)。

### 5. 单张 80 GB H100 / A100 最大能跑什么模型？
在 8K INT4（并发 = 1）下，100 个开源模型中有 **90 / 100** 可单卡运行，包括 **Mixtral 8x22B（141B MoE）**、**Mistral Large 123B** 以及 **GPT-OSS-120B（MoE）**（8K INT4 需 **62.88 GB**，128K INT4 需 **71.32 GB**）。

### 6. 开启 FP8 KV Cache 能省多少显存？
在 vLLM / SGLang 中开启 **FP8 KV Cache**（`--kv-cache-dtype fp8`）可将 KV Cache 显存占用直接减半（**节省 50%**）。例如 **Llama 3.3 70B（128K）** 的 KV Cache 从 **40.00 GB** 降至 **20.00 GB**；**Qwen3-14B（32K，4 并发）** 总显存从 **28.77 GB** 降至 **18.77 GB**，可在单张 24 GB RTX 4090 上稳定运行。

### 7. 为什么 Gemma 3 27B 在 128K 上下文下需要 77.39 GB？
Gemma 3 27B IT 采用 `62 layers × 16 KV heads × 128 head_dim`，从 8K 升至 128K 会新增 **+58.13 GB** FP16 KV Cache（INT4 总显存由 **19.26 GB** 跳升至 **77.39 GB**）。详情：[`/vram/gemma-3-27b`](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4)。

### 8. QLoRA（4-bit）微调与 BF16 LoRA 微调的显存差距有多大？
在 `r = 16` 且开启梯度检查点（gradient checkpointing）时，**QLoRA（4-bit）** 约需：**8B 模型 ~9–12 GB**、**32B 模型 ~24–30 GB**（48 GB L40S）、**70B–72B 模型 ~46–56 GB**（单卡 80 GB A100/H100）。完整指南：[`LORA-FINETUNING-VRAM-GUIDE.zh.md`](./LORA-FINETUNING-VRAM-GUIDE.zh.md)。

### 9. 哪些代码大模型能在 24 GB 显卡上跑满 128K 上下文？
100 模型数据集中有 3 款代码模型可在单张 24 GB 显卡上运行 **128K INT4（并发 = 1）**：**Qwen 2.5 Coder 7B**（**11.99 GB**）、**DeepSeek Coder V2 Lite 16B MoE**（**13.04 GB**）以及 **StarCoder2 15B**（**19.37 GB**）。

### 10. 在哪里可以按自定义上下文、并发数在线估算显存？
- **在线 GPU 显存计算器（6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **计费说明（按分钟计费，最低 1 分钟，销毁实例即停止计费 — 价格以定价页为准）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时 GPU 库存与部署：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)
