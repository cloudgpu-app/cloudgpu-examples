# 开源大模型按参数量分档显存参考（≤4B 到 1T MoE，2026）

[← 返回数据集 README](./README.zh.md) | [在线 GPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [参数档位汇总表 CSV](./open_llm_vram_param_tier_summary.csv) | [单卡档位选型指南](./GPU-TIER-SELECTION-GUIDE.zh.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app`）。跑一个 **7B**、**32B**、**70B**、**120B** 或 **671B** 开源大模型到底需要多少显存？下表将我们 **100 模型开源权重数据集**（`open_llm_vram_param_tier_summary.csv`，单并发，`总显存 = 权重 + KV Cache + 1.0 GB + 5% × 权重`）按参数量划分为 **6 个档位**，直接给出各档位的显存中位数、区间与常见显卡配置。

---

## 1. 按参数量分档的显存中位数与区间（8K 上下文，单并发）

| 参数量档位 | 数据集内模型数 | INT4 / Q4 (GB) | FP8 / INT8 (GB) | FP16 / BF16 (GB) | 常见显卡档位（INT4 → FP8） |
|---|---:|---:|---:|---:|---|
| **≤ 4B（端侧 / 轻量）** | 17 | **2.95** (1.35–6.00) | **4.29** (1.61–7.99) | **6.94** (2.12–11.98) | `1× RTX 3090 (24GB)` |
| **7B–14B（主流小模型）** | 32 | **6.40** (5.43–14.44) | **10.93** (9.42–21.63) | **19.85** (17.23–36.02) | `1× RTX 3090 / 4090 (24GB)` |
| **15B–35B（中尺寸）** | 26 | **18.22** (9.48–21.14) | **33.77** (17.72–39.41) | **65.80** (34.21–75.95) | `1× RTX 4090 (24GB)` → `1× L40S 48GB` |
| **40B–80B（旗舰稠密）** | 10 | **40.56** (24.00–44.45) | **77.63** (45.99–85.40) | **151.76** (89.99–167.30) | `1× L40S 48GB` → `1× A100/H100 80GB` |
| **90B–250B（大尺寸 / MoE）** | 6 | **65.61** (58.09–125.84) | **128.55** (113.74–249.22) | **254.44** (225.04–495.97) | `1× A100/H100 80GB` → `1× H200 141GB` |
| **300B–1T（超大 MoE）** | 9 | **353.81** (190.25–526.54) | **706.09** (376.62–1,051.54) | **1,410.64** (749.38–2,101.54) | `8× RTX 4090 48GB` → `8× H200 141GB` |

---

## 2. 32K 上下文下的显存中位数与区间（单并发）

| 参数量档位 | INT4 / Q4 32K (GB) | FP8 / INT8 32K (GB) | FP16 / BF16 32K (GB) | 32K 上下文关键选卡结论 |
|---|---:|---:|---:|---|
| **≤ 4B** | **4.83** (1.63–15.00) | **6.29** (1.89–16.99) | **8.81** (2.40–20.98) | 即使 FP16 也轻松适配单卡 24GB |
| **7B–14B** | **9.51** (6.20–33.19) | **13.77** (10.40–40.39) | **22.60** (18.71–54.77) | INT4/FP8 单卡 24GB；FP16 建议 32GB/48GB |
| **15B–35B** | **22.35** (10.19–30.88) | **38.78** (18.43–45.27) | **69.87** (34.92–81.58) | INT4 适配单卡 RTX 5090 (32GB)；FP8 适配单卡 48GB |
| **40B–80B** | **48.06** (27.00–51.95) | **85.13** (48.99–92.90) | **159.26** (92.99–174.80) | 70B INT4 在 32K 下突破 48GB → 建议单卡 80GB |
| **90B–250B** | **70.57** (62.40–130.25) | **133.52** (118.05–253.62) | **259.42** (229.35–500.38) | INT4 单卡 80GB；FP8 单卡 H200 141GB |
| **300B–1T** | **355.42** (198.88–528.14) | **707.69** (385.25–1,053.14) | **1,412.24** (758.00–2,103.14) | MLA 架构使 671B–1T 的 32K KV 增量不到 2 GB |

---

## 3. 部署与计算器链接

- **租用单卡与多卡 GPU：** [RTX 3090](https://cloudgpu.app/zh/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090](https://cloudgpu.app/zh/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S 48GB](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 80GB](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 141GB](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 192GB](https://cloudgpu.app/zh/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **在线 GPU 显存计算器（支持 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **价格说明（按分钟计费，1 分钟起，销毁即停止计费）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡库存：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*本文档由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
