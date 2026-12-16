# 2× & 4× Datacenter GPU LLM Guide: A100 / H100 / H200 / B200 (160GB–768GB) Sizing (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [8× H100 vs H200 vs B200 Cluster Guide](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.md) | [Multi-GPU Fit Matrix CSV](./open_llm_vram_multi_gpu_fit_matrix.csv)

We are the **CloudGPU team** (`https://cloudgpu.app`). Many production LLM deployments do not need a full 8-GPU node: **2× and 4× datacenter GPU configurations** (**160 GB to 768 GB total VRAM**) cover **91% to 100%** of open-weight LLMs in INT4/FP8—including **DeepSeek-R1/V3 671B in FP8 at 128K context (`714.13 GB`) on just 4× B200 (768 GB)**.

All numbers below come directly from our **100-model open-weight dataset** (`open_llm_vram_dataset.csv` and `open_llm_vram_multi_gpu_fit_matrix.csv`, single-user, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. How Many of the 100 Open-Weight LLMs Fit on 2× and 4× Datacenter GPU Tiers?

| Configuration (Total VRAM) | INT4 / AWQ / GPTQ (8K / 32K / 128K) | FP8 / INT8 (8K / 32K / 128K) | FP16 / BF16 (8K / 32K / 128K) | Key Capacity Milestone |
|---|---|---|---|---|
| **2× A100 / 2× H100 80GB (160 GB)** | **91 / 91 / 91** | **90 / 90 / 88** | **84 / 82 / 77** | Fits **70B FP16 32K** (`159.26 GB`) & **123B–141B FP8 32K** |
| **2× H200 141GB (282 GB)** | **95 / 95 / 94** | **91 / 91 / 91** | **89 / 89 / 88** | Fits **Qwen3-235B-A22B FP8 128K** (`271.25 GB`) & **405B INT4 128K** |
| **4× A100 / 4× H100 80GB (320 GB)** | **95 / 95 / 95** | **91 / 91 / 91** | **90 / 90 / 89** | Fits **480B INT4 128K** (`284.00 GB`) & **141B FP16 32K** (`304.10 GB`) |
| **2× B200 192GB (384 GB)** | **99 / 99 / 99** | **92 / 91 / 91** | **90 / 90 / 90** | Unlocks **DeepSeek-R1/V3 671B INT4 128K** (`361.85 GB`) on 2 GPUs |
| **4× H200 141GB (564 GB)** | **100 / 100 / 100** | **95 / 95 / 95** | **91 / 91 / 91** | Fits **100/100 INT4 128K** (incl. 1T Kimi K2) & **480B FP8 128K** |
| **4× B200 192GB (768 GB)** | **100 / 100 / 100** | **99 / 99 / 99** | **92 / 92 / 91** | Unlocks **DeepSeek-R1/V3 671B FP8 128K** (`714.13 GB`) on 4 GPUs |

---

## 2. Quick Selection Rules (TP=2 / TP=4 Datacenter Nodes)

- **2× A100 / 2× H100 (160 GB):** Clean fit for **70B FP16** (up to 32K) and **123B–141B FP8** (up to 32K).
- **2× H200 (282 GB) or 4× A100 / 4× H100 (320 GB):** Unlocks **Qwen3-235B-A22B FP8 128K** (`271.25 GB`) and **Llama 3.1 405B / Qwen3-Coder-480B INT4 128K**.
- **2× B200 (384 GB):** Runs **DeepSeek-R1/V3 671B INT4 128K** (`361.85 GB`) on just **2 GPUs** (**99/100** models in INT4).
- **4× H200 (564 GB):** Reaches **100/100 models in INT4 128K** (including **Kimi K2 1T MoE** at `534.58 GB`) and **95/100 in FP8 128K** (up to 480B).
- **4× B200 (768 GB):** Reaches **99/100 models in FP8 128K**, running **DeepSeek-R1/V3 671B FP8 128K** (`714.13 GB`) on half an 8-GPU node.

---

## 3. Deployment & Calculator Links

- **Rent A100 80GB:** [https://cloudgpu.app/rent-a100-80gb](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Rent H100 80GB:** [https://cloudgpu.app/rent-h100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Rent H200 141GB:** [https://cloudgpu.app/rent-h200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Rent B200 192GB:** [https://cloudgpu.app/rent-b200](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
