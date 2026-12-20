# 单卡最大上下文容量汇总指南（24GB 至 192GB 显存，FP16 vs FP8 KV Cache）

我们是 **CloudGPU 团队**。本直答参考基于公开数据集（`open_llm_vram_max_context_by_gpu.csv` 与 `open_llm_vram_max_context_summary.csv`，v2.34.1，更新于 2026-12-20），汇总 **100 个开源权重 LLM** 在 **24GB、32GB、48GB、80GB、141GB、192GB** 共 6 档单卡上能够运行 **8K、32K、128K、256K 上下文**的模型数量，并对比 **FP16 KV Cache** 与 **FP8 KV Cache**。

- **结构化数据**：[open_llm_vram_max_context_summary.csv](./open_llm_vram_max_context_summary.csv) | [open_llm_vram_max_context_summary.jsonl](./open_llm_vram_max_context_summary.jsonl)
- **在线显存计算器**：[CloudGPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator)
- **实时价格与部署**：[CloudGPU 价格页](https://cloudgpu.app/zh/pricing) | [部署页](https://cloudgpu.app/zh/deploy)（按分钟计费、1 分钟起、销毁即停止计费；单笔充值满 $100 送 $10、满 $500 送 $60，取高档位）

---

## 核心直接结论

1. **单卡 24GB（RTX 3090 / RTX 4090），INT4/Q4 精度：**
   - 8K 上下文可运行 **76 / 100** 个模型，32K 可运行 **61 / 100**（FP16 KV），128K 可运行 **36 / 100**（FP16 KV）。
   - 开启 **FP8 KV Cache** 后，单卡 24GB 的 128K 可运行模型数从 **36 升至 56（+20 个模型）**，256K 从 **18 翻倍至 36**。
2. **单卡 32GB（RTX 5090）vs 48GB（RTX 4090 48GB / L40S），INT4/Q4 精度：**
   - **32GB**：8K 可运行 **77** 个，32K 可运行 **76** 个（FP16 KV），128K 可运行 **45** 个（FP8 KV 为 **62** 个）。
   - **48GB**：8K 可运行 **85** 个，32K 可运行 **77** 个（FP8 KV 为 **85** 个），128K 可运行 **61** 个（FP8 KV 为 **76** 个）。
3. **单卡 80GB（A100/H100）、141GB（H200）与 192GB（B200）：**
   - **80GB INT4/Q4**：8K 可运行 **90** 个，128K 可运行 **85** 个（FP8 KV 为 **88** 个）。
   - **141GB INT4/Q4**：8K 可运行 **91** 个，128K 可运行 **90** 个（FP8 KV 为 **91** 个）。
   - **192GB INT4/Q4**：8K 可运行 **92** 个，128K 可运行 **91** 个；即便在 **FP16/BF16** 精度下，单卡 192GB 仍可运行 **85** 个（8K）和 **82** 个（128K，FP8 KV 为 **85** 个）。

---

## INT4 / Q4 单卡最大上下文汇总（100 个开源权重 LLM）

| 单卡显存 | 代表显卡 | KV 精度 | 达标 8K | 达标 32K | 达标 128K | 达标 256K | 可运行模型最大上下文中位数 (Tokens) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **24 GB** | RTX 3090 / RTX 4090 | FP16 KV | 76 | 61 | 36 | 18 | 118,013 |
| **24 GB** | RTX 3090 / RTX 4090 | FP8 KV | 76 | 75 | 56 | 36 | 236,027 |
| **32 GB** | RTX 5090 | FP16 KV | 77 | 76 | 45 | 25 | 167,706 |
| **32 GB** | RTX 5090 | FP8 KV | 77 | 77 | 62 | 45 | 335,413 |
| **48 GB** | RTX 4090 48GB / L40S | FP16 KV | 85 | 77 | 61 | 43 | 265,355 |
| **48 GB** | RTX 4090 48GB / L40S | FP8 KV | 85 | 85 | 76 | 61 | 530,710 |
| **80 GB** | A100 80GB / H100 80GB | FP16 KV | 90 | 89 | 85 | 62 | 456,556 |
| **80 GB** | A100 80GB / H100 80GB | FP8 KV | 90 | 90 | 88 | 85 | 913,112 |
| **141 GB** | H200 141GB | FP16 KV | 91 | 91 | 90 | 88 | 874,840 |
| **141 GB** | H200 141GB | FP8 KV | 91 | 91 | 91 | 90 | 1,749,680 |
| **192 GB** | B200 192GB | FP16 KV | 92 | 91 | 91 | 90 | 1,204,944 |
| **192 GB** | B200 192GB | FP8 KV | 92 | 91 | 91 | 91 | 2,409,889 |

---

## FP8 / INT8 与 FP16 / BF16 单卡 128K 容量对比（FP16 KV → FP8 KV）

| 单卡显存 | FP8 权重（达标 8K） | FP8 权重（达标 128K：FP16→FP8 KV） | FP16 权重（达标 8K） | FP16 权重（达标 128K：FP16→FP8 KV） |
| :--- | ---: | ---: | ---: | ---: |
| **24 GB** | 54 | 27 → 39 | 38 | 17 → 25 |
| **32 GB** | 59 | 39 → 50 | 42 | 26 → 34 |
| **48 GB** | 76 | 56 → 61 | 54 | 40 → 49 |
| **80 GB** | 83 | 75 → 77 | 75 | 60 → 62 |
| **141 GB** | 89 | 88 → 88 | 77 | 77 → 77 |
| **192 GB** | 90 | 90 → 90 | 85 | 82 → 85 |

---

## 计算公式与工具

$$\text{总显存} = \text{模型权重} + \text{KV Cache} + 1.0\text{ GB} + 0.05 \times \text{模型权重}$$

如需查询任意模型在指定单卡上的精确最大上下文长度，请访问 [CloudGPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator)；实时价格与可用显卡请见 [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing) 与 [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy)。
