# CloudGPU 开源大模型（LLM）显存需求数据集（100 个模型）

[English](./README.md) | **简体中文** | [日本語](./README.ja.md) | [Bahasa Indonesia](./README.id.md) | [العربية](./README.ar.md) | [हिन्दी](./README.hi.md) | [多卡指南（中文）](./MULTI-GPU-GUIDE.zh.md) | [推理引擎选卡（中文）](./VLLM-OLLAMA-SGLANG-SIZING.zh.md) | [量化显存（中文）](./QUANTIZATION-VRAM-GUIDE.zh.md) | [单卡最大上下文（中文）](./MAX-CONTEXT-BY-GPU.zh.md) | [MoE 显存（中文）](./MOE-VRAM-GUIDE.zh.md) | [LoRA 微调（中文）](./LORA-FINETUNING-VRAM-GUIDE.zh.md) | [KV Cache / FP8 KV（中文）](./KV-CACHE-VRAM-GUIDE.zh.md) | [单卡档位选型（中文）](./GPU-TIER-SELECTION-GUIDE.zh.md) | [多模态 VLM（中文）](./VLM-VRAM-GUIDE.zh.md) | [代码模型（中文）](./CODING-LLM-VRAM-GUIDE.zh.md) | [推理模型（中文）](./REASONING-LLM-VRAM-GUIDE.zh.md) | [小模型高并发（中文）](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.zh.md) | [128K 长上下文（中文）](./LONG-CONTEXT-128K-VRAM-GUIDE.zh.md) | [高频问答 FAQ（中文）](./AI-CITATION-FAQ.zh.md) | [OOM 显存排障（中文）](./VRAM-OOM-TROUBLESHOOTING-GUIDE.zh.md) | [多卡张量并行 TP（中文）](./MULTI-GPU-TENSOR-PARALLELISM-GUIDE.zh.md) | [旗舰模型显存对比（中文）](./FLAGSHIP-LLM-VRAM-COMPARISON.zh.md) | [24GB vs 32GB 单卡选型（中文）](./CONSUMER-GPU-24GB-32GB-LLM-GUIDE.zh.md) | [H100 vs H200 vs B200（中文）](./DATACENTER-GPU-H100-H200-B200-GUIDE.zh.md) | [L40S 48GB 指南（中文）](./L40S-48GB-LLM-VRAM-GUIDE.zh.md) | [多并发与 Batch Size 显存（中文）](./BATCH-CONCURRENCY-VRAM-SCALING-GUIDE.zh.md) | [FP8 KV 显存节省基准（中文）](./FP8-KV-CACHE-SAVINGS-BENCHMARK.zh.md) | [GGUF Q4/Q8/FP16（中文）](./GGUF-Q4-Q8-VRAM-GUIDE.zh.md) | [DeepSeek-R1 全家族（中文）](./DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.zh.md) | [Qwen3 全家族（中文）](./QWEN3-FAMILY-VRAM-GUIDE.zh.md) | [Llama 3 & 4 全家族（中文）](./LLAMA-3-AND-4-VRAM-GUIDE.zh.md) | [Gemma 3 & Mistral/Mixtral（中文）](./GEMMA-3-AND-MISTRAL-VRAM-GUIDE.zh.md) | [单卡 80GB A100 vs H100（中文）](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.zh.md) | [单卡 141GB H200（中文）](./SINGLE-GPU-141GB-H200-LLM-GUIDE.zh.md) | [单卡 192GB B200（中文）](./SINGLE-GPU-192GB-B200-LLM-GUIDE.zh.md) | [8× H100 vs H200 vs B200 集群（中文）](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.zh.md) | [多卡 4090 vs 5090（中文）](./MULTI-GPU-CONSUMER-4090-5090-LLM-GUIDE.zh.md) | [2×/4× A100/H100/H200/B200（中文）](./MULTI-GPU-2X-4X-A100-H100-H200-LLM-GUIDE.zh.md) | [单卡 3090 vs 4090 vs 5090（中文）](./SINGLE-GPU-RTX-3090-4090-5090-LLM-GUIDE.zh.md) | [单卡 48GB（4090 48GB vs L40S）（中文）](./SINGLE-GPU-48GB-4090-48GB-L40S-LLM-GUIDE.zh.md) | [GPT-OSS-120B & 20B（中文）](./GPT-OSS-120B-AND-20B-VRAM-GUIDE.zh.md) | [GLM-4.5 & Kimi K2（中文）](./GLM-4-5-AND-KIMI-K2-VRAM-GUIDE.zh.md) | [DeepSeek-V3 & V3.1（中文）](./DEEPSEEK-V3-VRAM-DEPLOYMENT-GUIDE.zh.md) | [按参数量分档显存（中文）](./LLM-PARAM-TIER-VRAM-SUMMARY-GUIDE.zh.md) | [KV Cache 增长汇总（GQA vs MLA）](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.zh.md) | [FP8 KV 节省汇总（并发=4）](./LLM-FP8-KV-SAVINGS-SUMMARY-GUIDE.zh.md) | [单卡最大上下文汇总（中文）](./LLM-MAX-CONTEXT-SUMMARY-GUIDE.zh.md) | [量化显存节省汇总（中文）](./LLM-QUANTIZATION-SAVINGS-SUMMARY-GUIDE.zh.md) | [Dense vs MoE 架构显存汇总（中文）](./LLM-ARCHITECTURE-VRAM-SUMMARY-GUIDE.zh.md) | [多卡集群显存覆盖汇总（中文）](./LLM-MULTI-GPU-SUMMARY-GUIDE.zh.md) | [按模型家族显存汇总（中文）](./LLM-MODEL-FAMILY-VRAM-SUMMARY-GUIDE.zh.md) | [并发显存开销汇总（1→4）](./LLM-CONCURRENCY-OVERHEAD-SUMMARY-GUIDE.zh.md) | [上下文显存增长汇总（8K→128K）](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.zh.md) | [单卡档位覆盖汇总（24GB–192GB）](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.zh.md) | [128K 长上下文汇总（中文）](./LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.zh.md) | [并发=4 单卡档位覆盖（FP16 vs FP8 KV）](./LLM-C4-GPU-TIER-COVERAGE-SUMMARY-GUIDE.zh.md) | [显存构成拆解（权重/KV/开销）](./LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.zh.md) | [量化单卡降档收益（中文）](./LLM-QUANTIZATION-DOWNGRADE-SUMMARY-GUIDE.zh.md)

我们是 **CloudGPU 团队**（[cloudgpu.app](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。本公开数据集提供可复现的 GPU 显存估算结果——涵盖模型权重、KV Cache、运行时开销与建议显卡配置——覆盖 **100 个主流开源权重 LLM** 在 **FP16/BF16（16-bit）**、**FP8/INT8（8-bit）** 与 **INT4/AWQ/GPTQ/Q4（4-bit）** 精度下，**8K、32K、128K** 上下文长度的显存占用（v1.3.0 包含 **900 行单并发主表** + **1,200 行并发=4 FP16/FP8 KV Cache 对比表**，提供 **CSV / JSONL / Parquet** 三种格式）。

- **在线显存计算器（支持中文等 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Hugging Face Space：** [https://huggingface.co/spaces/cloudgpuapp/gpu-vram-calculator](https://huggingface.co/spaces/cloudgpuapp/gpu-vram-calculator)
- **计费说明（按分钟计费，1 分钟起，销毁即停止计费，价格见官网）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡（以部署页为准）：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 高频问题直接答案（数据来自本数据集 v1.3.0）

### 跑 DeepSeek-R1（671B MoE）需要多大显存？租什么显卡？
在 **8K 上下文（并发 = 1）** 下，**DeepSeek-R1**（`671B` 总参数量，MLA 架构 KV Cache）的估算显存需求为：
- **FP16 / BF16（16-bit）：** **1,410.64 GB**（权重 `1,342.00 GB` + KV Cache `0.54 GB` + 开销 `68.10 GB`）→ 建议 `8× B200 (1,536 GB)`。
- **FP8 / INT8（8-bit）：** **706.09 GB**（权重 `671.00 GB` + KV Cache `0.54 GB` + 开销 `34.55 GB`）→ 建议 `8× H200 (1,128 GB)`。
- **INT4 / Q4（4-bit）：** **353.81 GB**（权重 `335.50 GB` + KV Cache `0.54 GB` + 开销 `17.78 GB`）→ 建议 `8× RTX 4090 48GB (384 GB)`。

完整拆解页：[cloudgpu.app/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4)。

### 跑 Llama 3.1 70B / Llama 3.3 70B 需要多大显存？
在 **8K 上下文（并发 = 1）** 下，**Llama 3.1 70B / Llama 3.3 70B**（`70.6B` 参数，GQA 架构）的估算显存需求为：
- **FP16 / BF16（16-bit）：** **151.76 GB**（权重 `141.20 GB` + KV Cache `2.50 GB` + 开销 `8.06 GB`）→ 建议 `2× A100 80GB` 或 `8× RTX 3090`。
- **FP8 / INT8（8-bit）：** **77.63 GB**（权重 `70.60 GB` + KV Cache `2.50 GB` + 开销 `4.53 GB`）→ 建议 `1× A100 80GB` 或 `4× RTX 3090`。
- **INT4 / Q4（4-bit）：** **40.56 GB**（权重 `35.30 GB` + KV Cache `2.50 GB` + 开销 `2.76 GB`）→ 建议 `1× L40S 48GB` 或 `2× RTX 3090`。

完整拆解页：[cloudgpu.app/vram/llama-3-1-70b](https://cloudgpu.app/vram/llama-3-1-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4)、[cloudgpu.app/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4)。

### 跑 Qwen3-32B 需要多大显存？
在 **8K 上下文（并发 = 1）** 下，**Qwen3-32B**（`32.8B` 参数，GQA 架构）的估算显存需求为：
- **FP16 / BF16（16-bit）：** **71.88 GB**（权重 `65.60 GB` + KV Cache `2.00 GB` + 开销 `4.28 GB`）→ 建议 `1× A100 80GB`。
- **FP8 / INT8（8-bit）：** **37.44 GB**（权重 `32.80 GB` + KV Cache `2.00 GB` + 开销 `2.64 GB`）→ 建议 `1× L40S 48GB`。
- **INT4 / Q4（4-bit）：** **20.22 GB**（权重 `16.40 GB` + KV Cache `2.00 GB` + 开销 `1.82 GB`）→ 建议 `1× RTX 4090 (24 GB)` 或 `1× RTX 3090 (24 GB)`。

完整拆解页：[cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4)。

---

## 24GB / 48GB / 80GB 显存能跑哪些开源大模型？（8K 上下文，并发 = 1）

| 显存档位 | 代表模型与精度 | 估算总显存 (GB) | 对应模型页与租卡入口 |
|---|---|---:|---|
| **24 GB**（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | **Qwen3-32B** (INT4)、**DeepSeek-R1-Distill-Qwen-32B** (INT4)、**Mistral Small 3.1 24B** (INT4)、**Llama 3.1 8B** (FP16) | 20.22 / 20.22 / 14.85 / 18.86 | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b)、[llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **48 GB**（[L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | **Llama 3.3 70B** (INT4)、**Llama 3.1 70B** (INT4)、**Qwen3-32B** (FP8)、**Qwen3-14B** (FP16) | 40.56 / 40.56 / 37.44 / 33.33 | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b)、[qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **80 GB**（[A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | **Llama 3.3 70B** (FP8)、**Llama 3.1 70B** (FP8)、**Qwen3-32B** (FP16)、**Mistral Small 3.1 24B** (FP16) | 77.63 / 77.63 / 71.88 / 52.65 | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b)、[llama-3-1-70b](https://cloudgpu.app/vram/llama-3-1-70b) |

---

## 长上下文与多并发：FP16 KV 与 FP8 KV 显存对比（128K 上下文，并发 = 4）

在 **128K 上下文（`131,072` tokens）**、**4 并发** 场景下，开启 **FP8 KV Cache** 可将 KV Cache 显存占用减半（数据来源：`open_llm_vram_concurrency_fp8kv.csv` / `.parquet`）：

| 模型 | 权重精度 | FP16 KV (GB) | 总显存（FP16 KV, GB） | FP8 KV (GB) | 总显存（FP8 KV, GB） | 节省显存 |
|---|---|---:|---:|---:|---:|---:|
| **Llama 3.3 70B Instruct** | INT4 / Q4 | 160.00 | **198.06** | 80.00 | **118.06** | **80.00 GB** |
| **Llama 3.3 70B Instruct** | FP8 / INT8 | 160.00 | **235.13** | 80.00 | **155.13** | **80.00 GB** |
| **Qwen3-32B** | INT4 / Q4 | 128.00 | **146.22** | 64.00 | **82.22** | **64.00 GB** |
| **Qwen3-32B** | FP8 / INT8 | 128.00 | **163.44** | 64.00 | **99.44** | **64.00 GB** |
| **DeepSeek-R1 (671B MoE, MLA)** | INT4 / Q4 | 34.31 | **387.59** | 17.16 | **370.43** | **17.16 GB** |
| **DeepSeek-R1 (671B MoE, MLA)** | FP8 / INT8 | 34.31 | **739.86** | 17.16 | **722.71** | **17.16 GB** |

---

## 估算口径（与官网计算器完全一致）

1. **模型权重（GB）：** `参数量 (B) × 每参数位数 ÷ 8`
2. **KV Cache（GB）：** 依据 Hugging Face 官方 `config.json`（层数、KV 头数、头维度或 MLA 参数）× 上下文长度 × 并发数 × KV 精度计算。
3. **运行时开销（GB）：** `1.0 GB + 模型权重的 5%`
4. **总显存（GB）：** `权重 + KV Cache + 运行时开销`

实际显存占用会因推理引擎（vLLM、SGLang、Ollama、llama.cpp）、批大小与 CUDA Graph 配置略有差异。

## 数据文件

- `open_llm_vram_dataset.csv` / `.jsonl` / `.parquet`：900 行（100 模型 × 3 精度 × 3 上下文 [8K/32K/128K]，并发 = 1，FP16 KV）
- `open_llm_vram_concurrency_fp8kv.csv` / `.jsonl` / `.parquet`：1,200 行（100 模型 × 3 精度 × 2 长上下文 [32K/128K] × 2 KV 精度 [FP16/FP8]，并发 = 4）
- `model_architecture_index.csv` / `.jsonl` / `.parquet`：100 行（100 个模型的 Hugging Face 仓库、官方 `config.json` 来源 URL、参数量、KV 架构类型与层数/头数配置）

完整字段说明、复现脚本（`generate_dataset.py`）与 BibTeX 引用格式见 [README.md](./README.md)。

## 许可

MIT License。由 **CloudGPU 团队**（[https://cloudgpu.app/zh/rent-gpu](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）维护。
