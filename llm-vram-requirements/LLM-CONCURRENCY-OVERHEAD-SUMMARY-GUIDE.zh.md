# 开源大模型并发显存开销汇总：1 → 4 并发用户显存跳升基准（100 个开源权重模型，2026）

[← 返回数据集中文总览](./README.zh.md) | [在线 GPU 显存计算器（中文）](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [FP8 KV 显存节省汇总（并发=4）](./LLM-FP8-KV-SAVINGS-SUMMARY-GUIDE.zh.md) | [English Version](./LLM-CONCURRENCY-OVERHEAD-SUMMARY-GUIDE.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app`）。将开源权重 LLM 从 **1 个并发用户扩展到 4 个并发用户** 需要额外增加多少 GPU 显存？基于我们的 **100 个开源权重模型数据集**（`open_llm_vram_dataset.csv` 与 `open_llm_vram_concurrency_fp8kv.csv`），我们生成了 20 行衍生汇总表（[`open_llm_vram_concurrency_overhead_summary.csv`](./open_llm_vram_concurrency_overhead_summary.csv) / [`.jsonl`](./open_llm_vram_concurrency_overhead_summary.jsonl)），量化了 INT4 权重下 **32K 与 128K** 上下文长度在 **FP16 vs FP8 KV Cache** 方案中 **并发 1 → 4 的显存跳升**（统一口径：`总显存 = 权重 + KV Cache + 1.0 GB + 5% × 权重`）。

---

## 1. 全部 100 个模型并发 1 → 4 显存跳升总览（INT4 权重）

| 上下文长度 | KV Cache 精度 | c=1 中位显存 (GB) | c=4 中位显存 (GB) | 中位新增显存 (GB) | 平均增幅 (%) | 单卡 24 GB 适配 (c=1 → c=4) | 单卡 48 GB 适配 (c=1 → c=4) | 单卡 80 GB 适配 (c=1 → c=4) |
|---|---|---:|---:|---:|---:|---|---|---|
| **32K** | **FP16 KV** | 16.89 | 33.60 | **+15.00** | **+93.72%** | 61 → **36** | 77 → **61** | 89 → **85** |
| **32K** | **FP8 KV** | 16.89 | 23.01 | **+5.00** | **+31.24%** | 61 → **56** | 77 → **76** | 89 → **88** |
| **128K** | **FP16 KV** | 33.60 | 95.75 | **+60.00** | **+174.06%** | 36 → **7** | 61 → **19** | 85 → **39** |
| **128K** | **FP8 KV** | 33.60 | 55.86 | **+20.00** | **+58.02%** | 36 → **18** | 61 → **43** | 85 → **62** |

---

## 2. 并发显存扩容高频问题直接答案

### 128K 上下文下，4 个并发用户比单用户多占多少显存？
**直接答案：** 在全部 100 个开源权重模型的 INT4 权重 + **FP16 KV Cache** 配置下，128K 上下文从 1 并发扩展到 4 并发，总显存中位数额外增加 **+60.00 GB**（平均增幅 **+174.06%**），单张 **80 GB 显卡**（如 [A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）可运行的模型数量从 **85 个骤降至 39 个**。

### 开启 FP8 KV Cache 能缓解多少并发显存开销？
**直接答案：** 在 vLLM / SGLang 中启用 **FP8 KV Cache**（`--kv-cache-dtype fp8`），可将 32K 上下文下 1→4 并发的新增显存中位数从 **+15.00 GB** 降至 **+5.00 GB**（让 **61 个模型中的 56 个**继续留在单张 **24 GB 显卡**如 [RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) 上）；在 128K 上下文下，新增显存中位数从 **+60.00 GB** 降至 **+20.00 GB**，单张 **48 GB [L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)** 适配模型数从 **19 个回升至 43 个**，单张 **80 GB** 显卡适配数从 **39 个回升至 62 个**。

---

## 3. CloudGPU 相关资源

- **在线 GPU 显存计算器（支持中文等 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **LLM 推理与 vLLM 专属 GPU 租用：** [LLM 推理租卡](https://cloudgpu.app/zh/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [vLLM 部署租卡](https://cloudgpu.app/zh/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **计费说明（按分钟计费，1 分钟起，销毁即停止计费，价格见官网）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡（以部署页为准）：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
