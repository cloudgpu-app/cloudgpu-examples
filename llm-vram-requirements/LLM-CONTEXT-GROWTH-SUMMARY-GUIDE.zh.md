# 开源大模型上下文长度显存增长汇总：8K vs 32K vs 128K（100 个开源权重模型，2026）

[← 返回数据集中文总览](./README.zh.md) | [在线 GPU 显存计算器（中文）](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache 增长汇总（GQA vs MLA）](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.zh.md) | [English Version](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app`）。将开源权重 LLM 的上下文长度从 **8K（`8,192`）→ 32K（`32,768`）→ 128K（`131,072`）** tokens 扩展时，会额外增加多少 GPU 显存？又有多少模型会因此超出单张 24 GB、48 GB 或 80 GB 显卡的显存上限？基于我们的 **100 个开源权重模型数据集**（`open_llm_vram_dataset.csv`），我们生成了 15 行衍生上下文显存增长汇总表（[`open_llm_vram_context_growth_summary.csv`](./open_llm_vram_context_growth_summary.csv) / [`.jsonl`](./open_llm_vram_context_growth_summary.jsonl)），覆盖 **全部 100 个模型** 与 4 个参数规模档位（`<=8B`、`9B-35B`、`36B-100B`、`>100B`）× **FP16、FP8、INT4** 精度（`concurrency=1`，FP16 KV Cache，统一口径：`总显存 = 权重 + KV Cache + 1.0 GB + 5% × 权重`）。

---

## 1. 8K → 32K → 128K 显存增长总览（INT4 / Q4，并发 = 1）

| 参数规模档位 | 模型数 | 8K 中位显存 (GB) | 32K 中位显存 (GB) | 128K 中位显存 (GB) | 8K→32K 中位增幅 | 8K→128K 中位增幅 | 24 GB 单卡适配 (8K→32K→128K) | 48 GB 单卡适配 (8K→32K→128K) | 80 GB 单卡适配 (8K→32K→128K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **全部 100 个模型** | 100 | **10.34** | **16.89** | **33.60** | +3.75 GB (+29.4%) | +18.75 GB (+147.0%) | **76 → 61 → 36** | **85 → 77 → 61** | **90 → 89 → 85** |
| **≤ 8B** | 28 | **4.12** | **6.72** | **15.34** | +2.53 GB (+48.8%) | +12.66 GB (+243.8%) | **28 → 28 → 25** | **28 → 28 → 26** | **28 → 28 → 28** |
| **9B – 35B** | 47 | **12.40** | **17.45** | **33.60** | +4.50 GB (+30.1%) | +22.50 GB (+150.7%) | **47 → 33 → 11** | **47 → 47 → 33** | **47 → 47 → 46** |
| **36B – 100B** | 10 | **40.56** | **48.06** | **78.06** | +7.50 GB (+18.2%) | +37.50 GB (+91.2%) | **1 → 0 → 0** | **10 → 2 → 2** | **10 → 10 → 9** |
| **> 100B** | 15 | **212.50** | **217.00** | **235.00** | +4.41 GB (+2.7%) | +22.04 GB (+13.4%) | 0 → 0 → 0 | 0 → 0 → 0 | **5 → 4 → 2** |

---

## 2. 全部 100 个模型在不同权重精度下的对比（8K → 32K → 128K）

| 权重精度 | 8K 中位显存 (GB) | 32K 中位显存 (GB) | 128K 中位显存 (GB) | 8K→32K 中位增幅 | 8K→128K 中位增幅 | 24 GB 单卡适配 (8K→128K) | 48 GB 单卡适配 (8K→128K) | 80 GB 单卡适配 (8K→128K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **FP16 / BF16 (16-bit)** | 34.66 | 38.37 | 64.56 | +3.75 GB (+8.3%) | +18.75 GB (+41.7%) | 38 → 17 | 54 → 40 | 75 → 60 |
| **FP8 / INT8 (8-bit)** | 18.20 | 24.61 | 45.02 | +3.75 GB (+16.0%) | +18.75 GB (+80.1%) | 54 → 27 | 76 → 56 | 83 → 75 |
| **INT4 / AWQ / GPTQ / Q4** | 10.34 | 16.89 | 33.60 | +3.75 GB (+29.4%) | +18.75 GB (+147.0%) | **76 → 36** | **85 → 61** | **90 → 85** |

---

## 3. 上下文显存扩容高频问题直接答案

### 从 8K 扩展到 32K 或 128K 上下文，需要多占多少显存？
**直接答案：** 在全部 100 个开源权重模型（FP16 KV Cache，并发=1）下，将上下文从 **8K 增至 32K**，显存中位数额外增加 **+3.75 GB**（INT4 增幅 `+29.4%`、FP8 `+16.0%`、FP16 `+8.3%`）；从 **8K 增至 128K**，显存中位数额外增加 **+18.75 GB**（INT4 增幅 `+147.0%`、FP8 `+80.1%`、FP16 `+41.7%`）。由于 KV Cache 随上下文长度线性增长且不受权重量化影响，中小参数 INT4 模型的相对显存增幅最为显著（`≤8B` 模型在 128K 下的中位增幅高达 `+243.8%`）。

### 128K 长上下文对单卡适配模型数量的影响有多大？
**直接答案：** 在 INT4（并发=1）配置下，单张 **24 GB 显卡**（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/zh/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）可运行的模型数从 8K 时的 **76 / 100** 降至 32K 时的 **61**、128K 时的 **36**，减少了 **40 个模型**（主要集中在 `9B–35B` 档位，从 `47 → 11`）。单张 **48 GB 显卡**（[L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/zh/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)）适配数从 **85 → 61**；而单张 **80 GB 显卡**（[A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）在 128K 上下文下仍可容纳 **85 / 100** 个模型。

---

## 4. CloudGPU 相关资源

- **在线 GPU 显存计算器（支持中文等 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **计费说明（按分钟计费，1 分钟起，销毁即停止计费，价格见官网）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡（以部署页为准）：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
