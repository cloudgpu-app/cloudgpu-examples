# KV Cache 显存计算与 FP8 KV 节省指南：GQA vs MLA 架构对比（2026）

[← 返回中文数据集卡片](./README.zh.md) | [English Version](./KV-CACHE-VRAM-GUIDE.md) | [在线显存计算器（中文）](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

我们是 **CloudGPU 团队**（[cloudgpu.app](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。在长上下文（32K–128K）或多并发部署开源大模型时，**KV Cache** 往往比模型权重本身更早成为显存瓶颈。

以下所有数字均直接来自公开的 **100 模型开源数据集**（`open_llm_vram_concurrency_fp8kv.csv` 与 `model_architecture_index.csv`），计算口径与官网 [CloudGPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) 及 Hugging Face 官方 `config.json` 架构参数完全一致。

---

## 1. KV Cache 显存怎么算？（GQA vs MLA）

在我们的 100 模型架构索引（`model_architecture_index.csv`）中，**93 个模型采用 GQA（分组查询注意力）**，**7 个模型采用 MLA（多头潜在注意力）**（DeepSeek-R1、DeepSeek-R1-0528、DeepSeek-V3、DeepSeek-V3.1、Kimi K2、DeepSeek-V2-Lite、DeepSeek-Coder-V2-Lite）。

- **GQA 公式：**
  `KV Cache (字节) = 2 × 层数 × KV 头数 × 头维度 × 上下文长度 × 并发数 × 单元素字节数`
- **MLA 公式：**
  `KV Cache (字节) = 层数 × (kv_lora_rank + qk_rope_head_dim) × 上下文长度 × 并发数 × 单元素字节数`
- **KV Cache 精度（单元素字节数）：**
  - `FP16 / BF16 KV`：**2 字节**
  - `FP8 KV`（vLLM / SGLang 启用 `--kv-cache-dtype fp8`）：**1 字节** — 直接将 KV Cache 显存减半（节省 **50%**）

总显存公式与官网计算器一致：`总显存 = 模型权重 + KV Cache + 运行时开销（1 GB + 权重的 5%）`。

---

## 2. 10 个热门模型 FP16 KV vs FP8 KV 对比（INT4 权重，并发 = 4）

| 模型 | KV 架构 | 上下文 | 权重 (GB) | FP16 KV (GB) | FP8 KV (GB) | FP8 节省 (GB) | 总显存 (FP16 KV) | 总显存 (FP8 KV) | 专属显存拆解页 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Gemma 3 27B IT** | GQA (62层, 16 KV头) | 32K | 13.70 | 62.00 | 31.00 | **31.00** | 77.39 GB | **46.39 GB** | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Gemma 3 27B IT** | GQA (62层, 16 KV头) | 128K | 13.70 | 248.00 | 124.00 | **124.00** | 263.38 GB | **139.38 GB** | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Llama 3.3 70B Instruct** | GQA (80层, 8 KV头) | 32K | 35.30 | 40.00 | 20.00 | **20.00** | 78.06 GB | **58.06 GB** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Llama 3.3 70B Instruct** | GQA (80层, 8 KV头) | 128K | 35.30 | 160.00 | 80.00 | **80.00** | 198.06 GB | **118.06 GB** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen3-32B** | GQA (64层, 8 KV头) | 32K | 16.40 | 32.00 | 16.00 | **16.00** | 50.22 GB | **34.22 GB** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | GQA (64层, 8 KV头) | 128K | 16.40 | 128.00 | 64.00 | **64.00** | 146.22 GB | **82.22 GB** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-235B-A22B (MoE)** | GQA (94层, 4 KV头) | 32K | 117.50 | 23.50 | 11.75 | **11.75** | 147.88 GB | **136.12 GB** | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Qwen3-235B-A22B (MoE)** | GQA (94层, 4 KV头) | 128K | 117.50 | 94.00 | 47.00 | **47.00** | 218.38 GB | **171.38 GB** | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Mistral Small 3.1 24B** | GQA (40层, 8 KV头) | 32K | 12.00 | 20.00 | 10.00 | **10.00** | 33.60 GB | **23.60 GB** | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Mistral Small 3.1 24B** | GQA (40层, 8 KV头) | 128K | 12.00 | 80.00 | 40.00 | **40.00** | 93.60 GB | **53.60 GB** | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Llama 3.1 8B Instruct** | GQA (32层, 8 KV头) | 32K | 4.01 | 16.00 | 8.00 | **8.00** | 21.22 GB | **13.22 GB** | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Llama 3.1 8B Instruct** | GQA (32层, 8 KV头) | 128K | 4.01 | 64.00 | 32.00 | **32.00** | 69.22 GB | **37.22 GB** | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen3-30B-A3B (MoE)** | GQA (48层, 4 KV头) | 32K | 15.25 | 12.00 | 6.00 | **6.00** | 29.01 GB | **23.01 GB** | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **Qwen3-30B-A3B (MoE)** | GQA (48层, 4 KV头) | 128K | 15.25 | 48.00 | 24.00 | **24.00** | 65.01 GB | **41.01 GB** | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **GPT-OSS-120B (MoE)** | GQA (36层, 8 KV头, hd=64) | 32K | 58.40 | 9.00 | 4.50 | **4.50** | 71.32 GB | **66.82 GB** | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **GPT-OSS-120B (MoE)** | GQA (36层, 8 KV头, hd=64) | 128K | 58.40 | 36.00 | 18.00 | **18.00** | 98.32 GB | **80.32 GB** | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **DeepSeek-R1 (671B MoE)** | MLA (61层, 512+64) | 32K | 335.50 | 8.58 | 4.29 | **4.29** | 361.85 GB | **357.56 GB** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | MLA (61层, 512+64) | 128K | 335.50 | 34.31 | 17.16 | **17.15** | 387.59 GB | **370.43 GB** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Kimi K2 (1T MoE)** | MLA (61层, 512+64) | 128K | 500.00 | 34.31 | 17.16 | **17.15** | 560.31 GB | **543.16 GB** | [/vram/kimi-k2](https://cloudgpu.app/vram/kimi-k2) |

---

## 3. 高频 KV Cache 问题直接答案

### 为什么 671B 的 DeepSeek-R1 比 70B 的 Llama 3.3 KV Cache 显存还小？
**直接答案：** DeepSeek-R1 采用 **MLA（多头潜在注意力）**，将 KV Cache 压缩为低秩潜在向量（`kv_lora_rank = 512`、`qk_rope_head_dim = 64`，共 61 层）。在 **128K 上下文、并发 = 4** 下，DeepSeek-R1 的 FP16 KV Cache 仅 **34.31 GB**（FP8 KV 仅 **17.16 GB**）；而 Llama 3.3 70B 采用 **GQA**（`80 层 × 8 KV 头 × 128 维度`），同条件下 FP16 KV Cache 高达 **160.00 GB**（FP8 KV 为 **80.00 GB**），是 DeepSeek-R1 的近 **4.7 倍**。

### 开启 FP8 KV Cache 什么时候能直接降一档显卡？
**直接答案：**
- **Mistral Small 3.1 24B（INT4，32K，并发 = 4）：** 从 **33.60 GB** 降至 **23.60 GB**，可直接装进单张 **24 GB 显卡**（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。
- **Qwen3-30B-A3B（INT4，32K，并发 = 4）：** 从 **29.01 GB** 降至 **23.01 GB**，可直接装进单张 **24 GB 显卡**。
- **Gemma 3 27B IT（INT4，32K，并发 = 4）：** 从 **77.39 GB**（需 80 GB 卡）降至 **46.39 GB**，可装进单张 **48 GB 显卡**（[L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。
- **Llama 3.3 70B（INT4，128K，并发 = 4）：** 从 **198.06 GB** 降至 **118.06 GB**，可装进单张 **141 GB H200**。

### 怎么在本地查询全部 100 个模型的 FP8 KV 节省量？
**直接答案：** 运行本仓库自带的 `query_examples.py` 脚本：
```bash
python3 query_examples.py --model gemma-3-27b --max-context
```
或直接打开 [CloudGPU 显存计算器（中文）](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) 实时调整精度、上下文与并发数。

---

## 4. 在 CloudGPU 查看显卡与计费

CloudGPU 支持**按分钟计费（1 分钟起，销毁即停止计费）**。实时价格见 [/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)，实时可用库存以 [/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) 为准。

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
