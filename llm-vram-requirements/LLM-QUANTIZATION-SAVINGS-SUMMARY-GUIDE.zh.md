# 开源大模型（LLM）量化显存节省汇总指南（FP16 → FP8 与 INT4，覆盖 100 个模型，2026）

[← 返回数据集中文总览](./README.zh.md) | [在线 GPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [量化显存指南（中文）](./QUANTIZATION-VRAM-GUIDE.zh.md) | [单卡最大上下文汇总（中文）](./LLM-MAX-CONTEXT-SUMMARY-GUIDE.zh.md)

我们是 **CloudGPU 团队**（[cloudgpu.app](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。把 **KV Cache** 和**运行时开销**都算进去后，权重量化到底能省多少总显存？基于我们的 **100 个开源权重 LLM 显存数据集**（`open_llm_vram_dataset.csv`），我们生成了 30 行衍生量化节省汇总表（[`open_llm_vram_quantization_savings_summary.csv`](./open_llm_vram_quantization_savings_summary.csv) / [`.jsonl`](./open_llm_vram_quantization_savings_summary.jsonl)），精确统计 **FP16 → FP8（8-bit）** 与 **FP16 → INT4（4-bit）** 在 **8K、32K、128K** 上下文长度下的总显存降幅与单卡适配增幅（口径：`总显存 = 权重 + KV Cache + 1.0 GB + 5% × 权重`，单并发，FP16 KV Cache）。

---

## 1. 100 个开源模型整体量化显存节省（8K / 32K / 128K 上下文）

| 上下文长度 | 量化路径 | FP16 总显存中位数 (GB) | 量化后总显存中位数 (GB) | 节省显存中位数 (GB) | 平均节省比例 (%) | 适配 24 GB 单卡（FP16 → 量化后） | 适配 48 GB 单卡（FP16 → 量化后） | 适配 80 GB 单卡（FP16 → 量化后） |
|---|---|---:|---:|---:|---:|---|---|---|
| **8K** | **FP16 → FP8** | 34.66 | 18.20 | 16.49 | **45.16%** | 38 → **54** | 54 → **76** | 75 → **83** |
| **8K** | **FP16 → INT4** | 34.66 | 10.34 | 24.73 | **67.73%** | 38 → **76** | 54 → **85** | 75 → **90** |
| **32K** | **FP16 → FP8** | 38.37 | 24.61 | 16.49 | **40.81%** | 35 → **49** | 52 → **75** | 73 → **77** |
| **32K** | **FP16 → INT4** | 38.37 | 16.89 | 24.73 | **61.22%** | 35 → **61** | 52 → **77** | 73 → **89** |
| **128K** | **FP16 → FP8** | 64.56 | 45.02 | 16.49 | **31.53%** | 17 → **27** | 40 → **56** | 60 → **75** |
| **128K** | **FP16 → INT4** | 64.56 | 33.60 | 24.73 | **47.29%** | 17 → **36** | 40 → **61** | 60 → **85** |

---

## 2. 按参数规模分档的量化显存节省（32K 上下文）

| 参数规模档位 | 模型数 | 量化路径 | FP16 中位数 (GB) | 量化后中位数 (GB) | 节省中位数 (GB) | 平均节省 (%) | 适配 24 GB | 适配 48 GB | 适配 80 GB |
|---|---:|---|---:|---:|---:|---:|---|---|---|
| **小模型（1B–10B）** | 37 | FP16 → FP8 | 18.71 | 10.73 | 7.67 | 33.71% | 35 → 36 | 37 → 37 | 37 → 37 |
| **小模型（1B–10B）** | 37 | FP16 → INT4 | 18.71 | 7.02 | 11.50 | 50.57% | 35 → **37** | 37 → 37 | 37 → 37 |
| **中等模型（11B–35B）** | 38 | FP16 → FP8 | 56.40 | 31.20 | 25.20 | 42.81% | 0 → 13 | 15 → **38** | 36 → 38 |
| **中等模型（11B–35B）** | 38 | FP16 → INT4 | 56.40 | 19.01 | 37.80 | 64.22% | 0 → **24** | 15 → **38** | 36 → 38 |
| **大模型（36B–80B）** | 10 | FP16 → FP8 | 159.26 | 85.13 | 74.13 | 46.78% | 0 → 0 | 0 → 0 | 0 → 2 |
| **大模型（36B–80B）** | 10 | FP16 → INT4 | 159.26 | 48.06 | 111.20 | 70.17% | 0 → 0 | 0 → 2 | 0 → **10** |
| **超大规模（81B+）** | 15 | FP16 → FP8 | 847.00 | 427.00 | 420.00 | 49.27% | 0 → 0 | 0 → 0 | 0 → 0 |
| **超大规模（81B+）** | 15 | FP16 → INT4 | 847.00 | 217.00 | 630.00 | 73.90% | 0 → 0 | 0 → 0 | 0 → 4 |

---

## 3. 高频问题直接答案

### INT4 量化真的能把大模型总显存省掉 75% 吗？
**直接答案：** 仅对模型权重成立，对总显存不成立。在我们覆盖 100 个模型的数据集中，**FP16 → INT4** 在 8K 上下文下平均节省总显存 **67.73%**，在 32K 下平均节省 **61.22%**，而在 128K 长上下文下平均只节省 **47.29%**——因为仅量化权重时，FP16 KV Cache 和固定 1 GB 运行时开销并不会随之缩小。

### 哪个参数档位的模型在单卡上最受益于 FP8 / INT4 量化？
**直接答案：** **11B–35B 中等模型**（共 38 个模型）。在 32K 上下文下，FP16 精度时 **38 个模型里没有任何 1 个能塞进 24 GB 单卡**，而量化到 FP8 后有 **13 个**可单卡运行，INT4 后有 **24 个**可单卡运行；在 **48 GB 单卡**（[L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/zh/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)）上，量化到 FP8 或 INT4 后 **全部 38 个模型均可单卡运行**。同样，**36B–80B 大模型**（10 个）在 32K 上下文下 INT4 量化后 **全部 10 个均可放进单张 80 GB 显卡**（[A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)），而 FP16 下为 0 个。

---

## 4. 相关 CloudGPU 工具与资源

- **在线 GPU 显存计算器（支持中文等 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **常用单卡租用入口：** [RTX 4090 (24 GB)](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S (48 GB)](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 80GB](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **计费与价格（按分钟计费，1 分钟起，销毁即停止计费，价格见官网）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡（以部署页为准）：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*本指南由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
