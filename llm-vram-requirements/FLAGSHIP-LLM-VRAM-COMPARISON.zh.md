# 旗舰开源大模型显存横向对比：DeepSeek-R1 vs Qwen3-235B vs Llama 3.3 70B vs Gemma 3 27B（2026）

[← 返回数据集 README（中文）](./README.zh.md) | [在线 GPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [高频问答 FAQ（中文）](./AI-CITATION-FAQ.zh.md) | [多卡张量并行 TP（中文）](./MULTI-GPU-TENSOR-PARALLELISM-GUIDE.zh.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app`）。工程团队在评估主流开源大模型时，通常需要在选择 GPU 档位之前，先横向对比各模型在 **8K**、**32K** 与 **128K** 上下文长度下的精确显存占用。

以下全部数据均直接来自我们的 **100 模型开源显存数据集**（`open_llm_vram_dataset.csv`，并发 = 1），统一采用可复现公式：`总显存 = 模型权重 + KV Cache + 1.0 GB + 5% × 模型权重`。

---

## 1. 旗舰模型显存横向对比表（INT4 / FP8 / FP16 × 8K / 32K / 128K）

| 模型（架构） | 精度 | 8K 上下文 (GB) | 32K 上下文 (GB) | 128K 上下文 (GB) | 入门显卡配置（8K → 128K） | 模型显存专页 |
|---|---|---|---|---|---|---|
| **Gemma 3 27B**（Dense, GQA） | INT4 / Q4 | **19.26** | **30.88** | **77.39** | 1× 24GB → 1× 80GB | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B**（Dense, GQA） | FP8 / INT8 | **33.64** | **45.27** | **91.77** | 1× 48GB → 1× 141GB / 2× 48GB | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B**（Dense, GQA） | FP16 / BF16 | **62.41** | **74.04** | **120.54** | 1× 80GB → 1× 141GB / 2× 80GB | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B**（Dense, GQA） | INT4 / Q4 | **40.56** | **48.06** | **78.06** | 1× 48GB → 1× 80GB | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B**（Dense, GQA） | FP8 / INT8 | **77.63** | **85.13** | **115.13** | 1× 80GB → 1× 141GB / 2× 80GB | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B**（Dense, GQA） | FP16 / BF16 | **151.76** | **159.26** | **189.26** | 1× 192GB / 2× 80GB | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B**（MoE） | INT4 / Q4 | **125.84** | **130.25** | **147.88** | 1× 141GB / 2× 80GB → 1× 192GB | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B**（MoE） | FP8 / INT8 | **249.22** | **253.62** | **271.25** | 2× 141GB / 4× 80GB | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B**（MoE） | FP16 / BF16 | **495.97** | **500.38** | **518.00** | 4× 141GB / 8× 80GB | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 671B**（MoE, MLA） | INT4 / Q4 | **353.81** | **355.42** | **361.85** | 2× 192GB / 4× 141GB / 8× 48GB | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 671B**（MoE, MLA） | FP8 / INT8 | **706.09** | **707.69** | **714.13** | 4× 192GB / 8× 141GB | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 671B**（MoE, MLA） | FP16 / BF16 | **1,410.64** | **1,412.24** | **1,418.68** | 8× 192GB (B200) | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. 关键架构结论

- **上下文增长带来的显存增量差异显著**：从 8K 增至 128K 时，Gemma 3 27B 增加 **+58.13 GB**，Llama 3.3 70B 增加 **+37.50 GB**，而采用 MLA 的 DeepSeek-R1 仅增加 **+8.04 GB**。
- **单卡典型适配档位**：
  - **24 GB（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）：** Gemma 3 27B INT4 8K（**19.26 GB**）。
  - **48 GB（[L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)）：** Llama 3.3 70B INT4 8K（**40.56 GB**）或 Gemma 3 27B FP8 32K（**45.27 GB**）。
  - **80 GB（[A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）：** Llama 3.3 70B FP8 8K（**77.63 GB**）或 INT4 128K（**78.06 GB**）。
  - **141 GB（[H200](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)）：** 单卡即可运行 Qwen3-235B-A22B INT4 至 32K（**130.25 GB**）。
  - **192 GB（[B200](https://cloudgpu.app/zh/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)）：** 单卡即可运行 Llama 3.3 70B FP16 128K（**189.26 GB**）或 Qwen3-235B-A22B INT4 128K（**147.88 GB**）。

---

## 3. 核对您的具体业务负载

- **在线 GPU 显存计算器（支持中文等 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **计费说明（按分钟计费，1 分钟起，销毁即停止计费，实时价格见官网）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
