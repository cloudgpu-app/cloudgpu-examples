# 8× H100 vs 8× H200 vs 8× B200 Cluster LLM Guide: 235B–1T Open-Weight VRAM & Deployment (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Multi-GPU Guide (2×/4×/8×)](./MULTI-GPU-GUIDE.md) | [H100 vs H200 vs B200 Guide](./DATACENTER-GPU-H100-H200-B200-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). Deploying frontier open-weight LLMs (235B–1T parameters) on a single 8-GPU node depends on total node HBM capacity: **8× H100 (640 GB)**, **8× H200 (1,128 GB)**, and **8× B200 (1,536 GB)**.

All numbers below come directly from our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`, single-user, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. How Many of the 100 Open-Weight LLMs Fit on Each 8× GPU Cluster?

| Cluster Tier (Total VRAM) | INT4 / AWQ / GPTQ (8K / 32K / 128K) | FP8 / INT8 (8K / 32K / 128K) | FP16 / BF16 (8K / 32K / 128K) | Key Capacity Milestone |
|---|---|---|---|---|
| **8× H100 (640 GB)** | **100 / 100** | **95 / 100** | **91 / 100** | Fits all 100 models in INT4 128K; fits up to 480B in FP8 & 235B in FP16 |
| **8× H200 (1,128 GB)** | **100 / 100** | **100 / 100** | **95 / 100** | Unlocks **100/100 in FP8 128K** (incl. 671B & 1T MoE) + 355B–480B in FP16 |
| **8× B200 (1,536 GB)** | **100 / 100** | **100 / 100** | **99 / 100** | Unlocks **DeepSeek-R1/V3 671B in full FP16/BF16 at 128K** on 1 node |

---

## 2. Frontier 235B–1T Model Sizing Matrix (8× H100 vs 8× H200 vs 8× B200)

| Model | INT4 128K (GB) | FP8 32K (GB) | FP8 128K (GB) | FP16 32K (GB) | FP16 128K (GB) | Minimum 8× Node (FP8 / FP16) | Dedicated VRAM Page |
|---|---|---|---|---|---|---|---|
| **Qwen3-235B-A22B (MoE)** | **147.88** | **253.62** | **271.25** | **500.38** | **518.00** | 8× H100 / 8× H100 | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **GLM-4.5 (355B MoE)** | **233.38** | **385.25** | **419.75** | **758.00** | **792.50** | 8× H100 / 8× H200 | [glm-4-5](https://cloudgpu.app/vram/glm-4-5?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Maverick (17B×128E)** | **235.00** | **427.00** | **445.00** | **847.00** | **865.00** | 8× H100 / 8× H200 | [llama-4-maverick](https://cloudgpu.app/vram/llama-4-maverick?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 405B Instruct** | **276.62** | **442.00** | **489.25** | **867.25** | **914.50** | 8× H100 / 8× H200 | [llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-Coder-480B-A35B (MoE)** | **284.00** | **512.75** | **536.00** | **1,016.75** | **1,040.00** | 8× H100 / 8× H200 | [qwen3-coder-480b-a35b](https://cloudgpu.app/vram/qwen3-coder-480b-a35b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MoE)** | **361.85** | **707.69** | **714.13** | **1,412.24** | **1,418.68** | 8× H200 / 8× B200 | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-V3 (671B MoE)** | **361.85** | **707.69** | **714.13** | **1,412.24** | **1,418.68** | 8× H200 / 8× B200 | [deepseek-v3](https://cloudgpu.app/vram/deepseek-v3?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Kimi K2 (1T MoE)** | **534.58** | **1,053.14** | **1,059.58** | 2,103.14 | 2,109.58 | 8× H200 / Multi-node | [kimi-k2](https://cloudgpu.app/vram/kimi-k2?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. Quick Selection Rules (TP=8 Single Node)

- **Choose 8× H100 (640 GB)** when running **INT4/AWQ** across any model up to 1T, **FP8** up to 480B (Llama 3.1 405B, Llama 4 Maverick, Qwen3-Coder-480B-A35B), or **FP16** up to 235B (Qwen3-235B-A22B).
- **Choose 8× H200 (1,128 GB)** when running **DeepSeek-R1/V3 (671B)** or **Kimi K2 (1T)** in **native FP8 at 128K context**, or **Llama 3.1 405B / Llama 4 Maverick / Qwen3-Coder-480B-A35B** in **full FP16/BF16**.
- **Choose 8× B200 (1,536 GB)** when running **DeepSeek-R1/V3 (671B) in full FP16/BF16 at 128K context** (1,418.68 GB) or when you need **>470 GB of KV-cache concurrency headroom** on **FP8 671B–1T** deployments.

---

## 4. Deployment & Calculator Links

- **Rent H100 80GB:** [https://cloudgpu.app/rent-h100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Rent H200 141GB:** [https://cloudgpu.app/rent-h200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Rent B200 192GB:** [https://cloudgpu.app/rent-b200](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
