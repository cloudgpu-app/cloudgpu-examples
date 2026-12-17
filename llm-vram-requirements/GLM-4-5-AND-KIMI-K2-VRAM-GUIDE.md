# GLM-4.5 (355B MoE) & Kimi K2 (1T MoE) VRAM Guide: Precision, Context & Cluster Sizing (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [MoE VRAM Guide](./MOE-VRAM-GUIDE.md) | [8× H100 vs H200 vs B200 Cluster Guide](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). **GLM-4.5 (355B MoE, GQA)** and **Kimi K2 (1T MoE, MLA)** are two frontier open-weight Mixture-of-Experts models with distinct memory profiles: **GLM-4.5** fits on **8× RTX 5090 (256 GB)** in INT4 up to 128K (`233.38 GB`) and **8× A100/H100 (640 GB)** in FP8 up to 128K (`419.75 GB`), while **Kimi K2** uses Multi-head Latent Attention (MLA) so its KV cache stays at just **8.58 GB at 128K**, fitting on **8× A100/H100 (640 GB)** in INT4 (`534.58 GB`) and **8× H200 (1,128 GB)** in FP8 (`1,059.58 GB`).

All numbers below come directly from our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`, single-user, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. GLM-4.5 (355B MoE) VRAM Requirements

| Precision | Context | Weights (GB) | KV Cache (GB) | Overhead (GB) | Total VRAM (GB) | Recommended GPU Config |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4 (4-bit)** | 8K | 177.50 | 2.88 | 9.88 | **190.25** | `1× B200 192GB` / `8× RTX 3090` / `4× A100 80GB` |
| **INT4 / Q4 (4-bit)** | 32K | 177.50 | 11.50 | 9.88 | **198.88** | `8× RTX 5090` / `4× A100 80GB` / `2× H200 141GB` |
| **INT4 / Q4 (4-bit)** | 128K | 177.50 | 46.00 | 9.88 | **233.38** | `8× RTX 5090` / `4× A100 80GB` / `2× H200 141GB` |
| **FP8 / INT8 (8-bit)** | 8K | 355.00 | 2.88 | 18.75 | **376.62** | `8× RTX 4090 48GB` / `8× A100 80GB` / `4× H200 141GB` |
| **FP8 / INT8 (8-bit)** | 32K | 355.00 | 11.50 | 18.75 | **385.25** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **FP8 / INT8 (8-bit)** | 128K | 355.00 | 46.00 | 18.75 | **419.75** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **FP16 / BF16 (16-bit)** | 8K | 710.00 | 2.88 | 36.50 | **749.38** | `8× H200 141GB` / `4× B200 192GB` |
| **FP16 / BF16 (16-bit)** | 32K | 710.00 | 11.50 | 36.50 | **758.00** | `8× H200 141GB` / `4× B200 192GB` |
| **FP16 / BF16 (16-bit)** | 128K | 710.00 | 46.00 | 36.50 | **792.50** | `8× H200 141GB` / `8× B200 192GB` |

- **Dedicated VRAM Page:** [https://cloudgpu.app/vram/glm-4-5](https://cloudgpu.app/vram/glm-4-5?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 2. Kimi K2 (1T MoE, MLA) VRAM Requirements

| Precision | Context | Weights (GB) | KV Cache (GB) | Overhead (GB) | Total VRAM (GB) | Recommended GPU Config |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4 (4-bit)** | 8K | 500.00 | 0.54 | 26.00 | **526.54** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **INT4 / Q4 (4-bit)** | 32K | 500.00 | 2.14 | 26.00 | **528.14** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **INT4 / Q4 (4-bit)** | 128K | 500.00 | 8.58 | 26.00 | **534.58** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **FP8 / INT8 (8-bit)** | 8K | 1,000.00 | 0.54 | 51.00 | **1,051.54** | `8× H200 141GB` / `8× B200 192GB` |
| **FP8 / INT8 (8-bit)** | 32K | 1,000.00 | 2.14 | 51.00 | **1,053.14** | `8× H200 141GB` / `8× B200 192GB` |
| **FP8 / INT8 (8-bit)** | 128K | 1,000.00 | 8.58 | 51.00 | **1,059.58** | `8× H200 141GB` / `8× B200 192GB` |
| **FP16 / BF16 (16-bit)** | 8K | 2,000.00 | 0.54 | 101.00 | **2,101.54** | Multi-node (`2× 8× H200` / `2× 8× B200`) |
| **FP16 / BF16 (16-bit)** | 32K | 2,000.00 | 2.14 | 101.00 | **2,103.14** | Multi-node (`2× 8× H200` / `2× 8× B200`) |
| **FP16 / BF16 (16-bit)** | 128K | 2,000.00 | 8.58 | 101.00 | **2,109.58** | Multi-node (`2× 8× H200` / `2× 8× B200`) |

- **Dedicated VRAM Page:** [https://cloudgpu.app/vram/kimi-k2](https://cloudgpu.app/vram/kimi-k2?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 3. Deployment & Calculator Links

- **Rent A100 / H100 / H200 / B200 Clusters:** [A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 80GB](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 141GB](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 192GB](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Rent Multi-GPU RTX 4090 48GB / RTX 5090:** [RTX 4090 48GB](https://cloudgpu.app/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
