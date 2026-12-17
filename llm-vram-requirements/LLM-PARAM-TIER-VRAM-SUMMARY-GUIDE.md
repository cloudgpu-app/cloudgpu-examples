# Open-Weight LLM VRAM by Parameter Size (≤4B to 1T MoE): 2026 Sizing Reference

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Parameter-Tier Summary CSV](./open_llm_vram_param_tier_summary.csv) | [Single-GPU Tier Selection](./GPU-TIER-SELECTION-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). How much GPU VRAM does a **7B**, **32B**, **70B**, **120B**, or **671B** open-weight LLM actually need? Below is the direct-answer summary grouped into **6 parameter tiers** across all **100 models** in our open-weight dataset (`open_llm_vram_param_tier_summary.csv`, single-user, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. Median & Range VRAM by Parameter Tier (8K Context, Single User)

| Parameter Tier | Models in Dataset | INT4 / Q4 (GB) | FP8 / INT8 (GB) | FP16 / BF16 (GB) | Typical GPU Tier (INT4 → FP8) |
|---|---:|---:|---:|---:|---|
| **≤ 4B (Edge / Small)** | 17 | **2.95** (1.35–6.00) | **4.29** (1.61–7.99) | **6.94** (2.12–11.98) | `1× RTX 3090 (24GB)` |
| **7B–14B (Mainstream Small)** | 32 | **6.40** (5.43–14.44) | **10.93** (9.42–21.63) | **19.85** (17.23–36.02) | `1× RTX 3090 / 4090 (24GB)` |
| **15B–35B (Mid-Size)** | 26 | **18.22** (9.48–21.14) | **33.77** (17.72–39.41) | **65.80** (34.21–75.95) | `1× RTX 4090 (24GB)` → `1× L40S 48GB` |
| **40B–80B (Flagship Dense)** | 10 | **40.56** (24.00–44.45) | **77.63** (45.99–85.40) | **151.76** (89.99–167.30) | `1× L40S 48GB` → `1× A100/H100 80GB` |
| **90B–250B (Large / MoE)** | 6 | **65.61** (58.09–125.84) | **128.55** (113.74–249.22) | **254.44** (225.04–495.97) | `1× A100/H100 80GB` → `1× H200 141GB` |
| **300B–1T (Frontier MoE)** | 9 | **353.81** (190.25–526.54) | **706.09** (376.62–1,051.54) | **1,410.64** (749.38–2,101.54) | `8× RTX 4090 48GB` → `8× H200 141GB` |

---

## 2. Median & Range VRAM at 32K Context (Single User)

| Parameter Tier | INT4 / Q4 32K (GB) | FP8 / INT8 32K (GB) | FP16 / BF16 32K (GB) | Key Takeaway at 32K |
|---|---:|---:|---:|---|
| **≤ 4B** | **4.83** (1.63–15.00) | **6.29** (1.89–16.99) | **8.81** (2.40–20.98) | Easily fits on 1× 24GB GPU even in FP16 |
| **7B–14B** | **9.51** (6.20–33.19) | **13.77** (10.40–40.39) | **22.60** (18.71–54.77) | Fits on 1× 24GB in INT4/FP8; 32GB/48GB for FP16 |
| **15B–35B** | **22.35** (10.19–30.88) | **38.78** (18.43–45.27) | **69.87** (34.92–81.58) | 1× RTX 5090 (32GB) for INT4; 1× 48GB for FP8 |
| **40B–80B** | **48.06** (27.00–51.95) | **85.13** (48.99–92.90) | **159.26** (92.99–174.80) | 70B INT4 crosses 48GB at 32K → use 1× 80GB |
| **90B–250B** | **70.57** (62.40–130.25) | **133.52** (118.05–253.62) | **259.42** (229.35–500.38) | 1× 80GB for INT4; 1× H200 141GB for FP8 |
| **300B–1T** | **355.42** (198.88–528.14) | **707.69** (385.25–1,053.14) | **1,412.24** (758.00–2,103.14) | MLA keeps 32K KV delta under 2 GB on 671B–1T |

---

## 3. Deployment & Calculator Links

- **Rent Single & Multi-GPU Instances:** [RTX 3090](https://cloudgpu.app/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S 48GB](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 80GB](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 141GB](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 192GB](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
