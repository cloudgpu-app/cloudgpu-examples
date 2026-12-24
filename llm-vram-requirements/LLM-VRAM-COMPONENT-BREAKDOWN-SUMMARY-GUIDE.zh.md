# 开源大模型显存构成拆解汇总：权重 vs KV Cache vs 运行时开销（100 个模型，2026）

[← 返回数据集中文总览](./README.zh.md) | [在线 GPU 显存计算器（中文）](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [上下文显存增长汇总（8K→128K）](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.zh.md) | [English Version](./LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app`）。部署开源权重 LLM 时，GPU 显存到底花在了哪里——**模型权重、KV Cache 还是运行时开销**？基于我们的 **100 个开源权重模型数据集**（`open_llm_vram_dataset.csv`），我们生成了 9 行衍生显存构成拆解表（[`open_llm_vram_component_breakdown_summary.csv`](./open_llm_vram_component_breakdown_summary.csv) / [`.jsonl`](./open_llm_vram_component_breakdown_summary.jsonl)），覆盖 **8K、32K、128K** 上下文长度 × **FP16、FP8、INT4** 权重精度（`concurrency=1`，FP16 KV Cache，统一口径：`总显存 = 权重 + KV Cache + 1.0 GB + 5% × 权重`）。

---

## 1. 100 个开源大模型显存构成中位数拆解（并发 = 1）

| 上下文 | 精度 | 中位总显存 (GB) | 中位权重 (GB) | 中位权重占比 (%) | 中位 KV Cache (GB) | 中位 KV 占比 (%) | 中位开销 (GB) | 中位开销占比 (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **8K** | **FP16** | 34.66 | 31.40 | **89.3%** | 1.25 | 2.8% | 2.57 | 7.4% |
| **8K** | **FP8** | 18.20 | 15.70 | **84.0%** | 1.25 | 5.3% | 1.79 | 9.6% |
| **8K** | **INT4** | 10.34 | 7.85 | **75.0%** | 1.25 | 9.8% | 1.39 | 12.9% |
| **32K** | **FP16** | 38.37 | 31.40 | **82.6%** | 5.00 | 10.3% | 2.57 | 6.2% |
| **32K** | **FP8** | 24.61 | 15.70 | **72.9%** | 5.00 | 18.4% | 1.79 | 7.1% |
| **32K** | **INT4** | 16.89 | 7.85 | **59.0%** | 5.00 | **30.3%** | 1.39 | 8.8% |
| **128K** | **FP16** | 64.56 | 31.40 | **64.2%** | 20.00 | **31.4%** | 2.57 | 4.8% |
| **128K** | **FP8** | 45.02 | 15.70 | **48.4%** | 20.00 | **47.4%** | 1.79 | 4.8% |
| **128K** | **INT4** | 33.60 | 7.85 | **32.5%** | 20.00 | **63.5%** | 1.39 | 4.8% |

---

## 2. 显存构成高频问题直接答案

### LLM 显存中，模型权重和 KV Cache 各占多大比例？
**直接答案：** 在 **8K 上下文**（并发=1）下，**模型权重**在所有精度中均占主导（FP16 中位占比 **89.3%**、FP8 **84.0%**、INT4 **75.0%**），而 FP16 KV Cache 占比不到 **10%**（`2.8%–9.8%`）。到了 **128K 长上下文**，量化模型的显存结构发生反转：**FP8** 下权重（**48.4%**）与 KV Cache（**47.4%**）几乎各占一半；**INT4** 下 **KV Cache（63.5%）** 接近 **模型权重（32.5%）** 的两倍。

### 除了权重和 KV Cache，还需要预留多少运行时开销？
**直接答案：** 按 CloudGPU 计算器统一口径（`开销 = 1.0 GB + 5% × 权重`），INT4、FP8、FP16 的运行时开销中位数分别为 **1.39 GB**、**1.79 GB** 和 **2.57 GB**——在 8K 短上下文 INT4 模型中占总显存的 **12.9%**，而在 128K 长上下文下随着 KV Cache 膨胀降至 **4.8%**。

---

## 3. CloudGPU 相关资源

- **在线 GPU 显存计算器（支持中文等 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **LLM 推理与 vLLM 专属 GPU 租用：** [LLM 推理租卡](https://cloudgpu.app/zh/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [vLLM 部署租卡](https://cloudgpu.app/zh/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **计费说明（按分钟计费，1 分钟起，销毁即停止计费，价格见官网）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡（以部署页为准）：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
