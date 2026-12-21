# 按模型家族分类的开源大模型显存汇总指南（100 个模型，32K 上下文，2026）

[← 返回数据集中文总览](./README.zh.md) | [在线 GPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [按参数量分档显存（中文）](./LLM-PARAM-TIER-VRAM-SUMMARY-GUIDE.zh.md) | [Dense vs MoE 架构显存汇总（中文）](./LLM-ARCHITECTURE-VRAM-SUMMARY-GUIDE.zh.md)

我们是 **CloudGPU 团队**（[cloudgpu.app](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。在 **32K 上下文**下，各大开源权重模型家族分别需要多少 GPU 显存？基于我们的 **100 个开源权重 LLM 显存数据集**（`open_llm_vram_dataset.csv`），我们生成了 30 行衍生模型家族汇总表（[`open_llm_vram_model_family_summary.csv`](./open_llm_vram_model_family_summary.csv) / [`.jsonl`](./open_llm_vram_model_family_summary.jsonl)），覆盖 **Qwen (24)、DeepSeek (12)、Llama (11)、Mistral / Mixtral (11)、Gemma (7)、Phi (6)、GLM (4)、GPT-OSS (2)、Kimi (1) 及其他开源模型 (22)** 在 FP16、FP8 与 INT4 下的显存区间与单卡适配数（口径：`总显存 = 权重 + KV Cache + 1.0 GB + 5% × 权重`，并发=1，FP16 KV Cache）。

---

## 1. INT4 / Q4 按模型家族显存区间与单卡适配汇总（32K 上下文）

| 模型家族 | 模型数 | 最小显存 (GB) | 中位数显存 (GB) | 最大显存 (GB) | 适配 24 GB | 适配 48 GB | 适配 80 GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen** | 24 | 1.63 | 14.73 | 260.75 | **15** | **20** | **22** |
| **DeepSeek** | 12 | 2.66 | 20.49 | 355.42 | **6** | **7** | **8** |
| **Llama** | 11 | 2.65 | 48.06 | 229.38 | **4** | **5** | **9** |
| **Mistral / Mixtral** | 11 | 8.81 | 18.60 | 82.03 | **8** | **9** | **10** |
| **Gemma** | 7 | 2.34 | 16.33 | 30.88 | **5** | **7** | **7** |
| **Phi** | 6 | 7.02 | 14.96 | 27.00 | **5** | **6** | **6** |
| **GLM** | 4 | 7.19 | 41.05 | 198.88 | **2** | **2** | **3** |
| **GPT-OSS** | 2 | 13.53 | 39.05 | 64.57 | **1** | **1** | **2** |
| **Kimi** | 1 | 528.14 | 528.14 | 528.14 | 0 | 0 | 0 |
| **其他开源模型** | 22 | 4.83 | 10.86 | 51.95 | **15** | **20** | **22** |

---

## 2. 按模型家族选卡高频问题直接答案

### 32K 上下文 INT4 下，哪些开源模型家族可以 100% 放进单张 48GB 或 80GB 显卡？
**直接答案：** 在 32K 上下文 INT4 下，**全部 7 个 Gemma 模型**（最高 `30.88 GB`）与 **全部 6 个 Phi 模型**（最高 `27.00 GB`）均可放进单张 **48 GB 显卡**（[L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/zh/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。在单张 **80 GB 显卡**（[A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）上，**全部 2 个 GPT-OSS 模型**（20B 与 120B，最高 `64.57 GB`）以及 **全部 22 个其他开源模型**（最高 `51.95 GB`）也可 100% 单卡运行。

### 单张 24GB 显卡（RTX 4090 / RTX 3090）在哪些家族里可选模型最多？
**直接答案：** **Qwen**（32K INT4 下 `15 / 24` 个模型适配 24 GB）、**其他开源模型**（`15 / 22`）、**Mistral / Mixtral**（`8 / 11`）、**DeepSeek**（`6 / 12`，主要为 R1-Distill 与 Lite 系列）、**Gemma**（`5 / 7`）和 **Phi**（`5 / 6`）。DeepSeek、Qwen、Llama、GLM 与 Kimi 中的超大规模 MoE 模型需要 80GB+ 单卡或多卡集群。

---

## 3. 相关 CloudGPU 工具与资源

- **在线 GPU 显存计算器（支持中文等 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **各家族深度指南：** [DeepSeek-R1](./DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.zh.md) · [Qwen3](./QWEN3-FAMILY-VRAM-GUIDE.zh.md) · [Llama 3 & 4](./LLAMA-3-AND-4-VRAM-GUIDE.zh.md) · [Gemma 3 & Mistral](./GEMMA-3-AND-MISTRAL-VRAM-GUIDE.zh.md) · [GPT-OSS](./GPT-OSS-120B-AND-20B-VRAM-GUIDE.zh.md) · [GLM-4.5 & Kimi K2](./GLM-4-5-AND-KIMI-K2-VRAM-GUIDE.zh.md)
- **计费与价格（按分钟计费，1 分钟起，销毁即停止计费，价格见官网）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡（以部署页为准）：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*本指南由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
