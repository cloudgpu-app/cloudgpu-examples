# DeepSeek-V3 & DeepSeek-V3.1 (671B MoE) + V2-Lite VRAM Guide: MLA & Cluster Sizing (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [DeepSeek-R1 Family Guide](./DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.md) | [8× H100 vs H200 vs B200 Cluster Guide](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). **DeepSeek-V3** and **DeepSeek-V3.1** (`671B` total parameters, MoE) share the same Multi-head Latent Attention (MLA) architecture, keeping single-user KV cache to just **0.54 GB at 8K** and **8.58 GB at 128K**. As a result, both models fit on **8× RTX 4090 48GB (384 GB)** in INT4 (`353.81–361.85 GB`), **8× H200 (1,128 GB)** in native FP8 (`706.09–714.13 GB`), and **8× B200 (1,536 GB)** in FP16/BF16 (`1,410.64–1,418.68 GB`).

All numbers below come directly from our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`, single-user, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. DeepSeek-V3 & DeepSeek-V3.1 (671B MoE, MLA) VRAM Requirements

| Precision | Context | Weights (GB) | KV Cache (GB) | Overhead (GB) | Total VRAM (GB) | Recommended GPU Config |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4 (4-bit)** | 8K | 335.50 | 0.54 | 17.78 | **353.81** | `8× RTX 4090 48GB` / `8× A100 80GB` / `4× H200 141GB` |
| **INT4 / Q4 (4-bit)** | 32K | 335.50 | 2.14 | 17.78 | **355.42** | `8× RTX 4090 48GB` / `8× A100 80GB` / `4× H200 141GB` |
| **INT4 / Q4 (4-bit)** | 128K | 335.50 | 8.58 | 17.78 | **361.85** | `8× RTX 4090 48GB` / `8× A100 80GB` / `4× H200 141GB` |
| **FP8 / INT8 (8-bit)** | 8K | 671.00 | 0.54 | 34.55 | **706.09** | `8× H200 141GB` / `4× B200 192GB` |
| **FP8 / INT8 (8-bit)** | 32K | 671.00 | 2.14 | 34.55 | **707.69** | `8× H200 141GB` / `4× B200 192GB` |
| **FP8 / INT8 (8-bit)** | 128K | 671.00 | 8.58 | 34.55 | **714.13** | `8× H200 141GB` / `4× B200 192GB` |
| **FP16 / BF16 (16-bit)** | 8K | 1,342.00 | 0.54 | 68.10 | **1,410.64** | `8× B200 192GB` |
| **FP16 / BF16 (16-bit)** | 32K | 1,342.00 | 2.14 | 68.10 | **1,412.24** | `8× B200 192GB` |
| **FP16 / BF16 (16-bit)** | 128K | 1,342.00 | 8.58 | 68.10 | **1,418.68** | `8× B200 192GB` |

- **Dedicated VRAM Pages:** [deepseek-v3](https://cloudgpu.app/vram/deepseek-v3?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [deepseek-v3-1](https://cloudgpu.app/vram/deepseek-v3-1?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 2. DeepSeek-V2-Lite (15.7B MoE, MLA) Single-GPU VRAM Requirements

| Precision | Context | Weights (GB) | KV Cache (GB) | Overhead (GB) | Total VRAM (GB) | Recommended GPU Config |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4 (4-bit)** | 8K / 32K / 128K | 7.85 | 0.24 / 0.95 / 3.80 | 1.39 | **9.48 / 10.19 / 13.04** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **FP8 / INT8 (8-bit)** | 8K / 32K / 128K | 15.70 | 0.24 / 0.95 / 3.80 | 1.79 | **17.72 / 18.43 / 21.28** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **FP16 / BF16 (16-bit)** | 8K / 32K / 128K | 31.40 | 0.24 / 0.95 / 3.80 | 2.57 | **34.21 / 34.92 / 37.77** | `1× L40S 48GB` / `1× RTX 4090 48GB` |

- **Dedicated VRAM Page:** [deepseek-v2-lite](https://cloudgpu.app/vram/deepseek-v2-lite?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 3. Deployment & Calculator Links

- **Rent H200 / B200 / A100 Clusters:** [H200 141GB](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 192GB](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Rent RTX 4090 48GB / L40S / RTX 3090:** [RTX 4090 48GB](https://cloudgpu.app/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S 48GB](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 3090](https://cloudgpu.app/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
