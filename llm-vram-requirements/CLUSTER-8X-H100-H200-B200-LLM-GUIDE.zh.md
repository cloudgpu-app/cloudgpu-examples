# 8× H100 vs 8× H200 vs 8× B200 集群级 LLM 显存与部署指南：235B–1T 开源大模型选型（2026）

[← 返回数据集 README](./README.zh.md) | [在线显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [多卡部署指南（2×/4×/8×）](./MULTI-GPU-GUIDE.zh.md) | [H100 vs H200 vs B200 指南](./DATACENTER-GPU-H100-H200-B200-GUIDE.zh.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app`）。在单节点 8 卡集群上部署 235B–1T 参数量级的前沿开源权重 LLM，核心瓶颈在于整机 HBM 总显存：**8× H100（640 GB）**、**8× H200（1,128 GB）** 与 **8× B200（1,536 GB）**。

下文全部数值均直接来自我们的 **100 模型开源权重数据集**（`open_llm_vram_dataset.csv`，单并发，计算口径：`总显存 = 权重 + KV Cache + 1.0 GB + 权重 × 5%`）。

---

## 1. 100 个开源权重 LLM 在三档 8× GPU 集群上的适配数量

| 集群规格（总显存） | INT4 / AWQ / GPTQ（8K / 32K / 128K） | FP8 / INT8（8K / 32K / 128K） | FP16 / BF16（8K / 32K / 128K） | 核心容量里程碑 |
|---|---|---|---|---|
| **8× H100（640 GB）** | **100 / 100** | **95 / 100** | **91 / 100** | 全部 100 模型 INT4 128K 可跑；FP8 覆盖至 480B、FP16 覆盖至 235B |
| **8× H200（1,128 GB）** | **100 / 100** | **100 / 100** | **95 / 100** | 解锁 **100/100 FP8 128K**（含 671B 与 1T MoE）及 355B–480B 全精度 FP16 |
| **8× B200（1,536 GB）** | **100 / 100** | **100 / 100** | **99 / 100** | 解锁单节点 **DeepSeek-R1/V3 671B 全精度 FP16/BF16 128K** |

---

## 2. 前沿 235B–1T 模型显存与 8 卡节点选型矩阵

| 模型 | INT4 128K (GB) | FP8 32K (GB) | FP8 128K (GB) | FP16 32K (GB) | FP16 128K (GB) | 最低 8× 节点（FP8 / FP16） | 模型专属显存页 |
|---|---|---|---|---|---|---|---|
| **Qwen3-235B-A22B (MoE)** | **147.88** | **253.62** | **271.25** | **500.38** | **518.00** | 8× H100 / 8× H100 | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **GLM-4.5 (355B MoE)** | **233.38** | **385.25** | **419.75** | **758.00** | **792.50** | 8× H100 / 8× H200 | [glm-4-5](https://cloudgpu.app/vram/glm-4-5?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Maverick (17B×128E)** | **235.00** | **427.00** | **445.00** | **847.00** | **865.00** | 8× H100 / 8× H200 | [llama-4-maverick](https://cloudgpu.app/vram/llama-4-maverick?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 405B Instruct** | **276.62** | **442.00** | **489.25** | **867.25** | **914.50** | 8× H100 / 8× H200 | [llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-Coder-480B-A35B (MoE)** | **284.00** | **512.75** | **536.00** | **1,016.75** | **1,040.00** | 8× H100 / 8× H200 | [qwen3-coder-480b-a35b](https://cloudgpu.app/vram/qwen3-coder-480b-a35b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MoE)** | **361.85** | **707.69** | **714.13** | **1,412.24** | **1,418.68** | 8× H200 / 8× B200 | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-V3 (671B MoE)** | **361.85** | **707.69** | **714.13** | **1,412.24** | **1,418.68** | 8× H200 / 8× B200 | [deepseek-v3](https://cloudgpu.app/vram/deepseek-v3?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Kimi K2 (1T MoE)** | **534.58** | **1,053.14** | **1,059.58** | 2,103.14 | 2,109.58 | 8× H200 / 多节点 | [kimi-k2](https://cloudgpu.app/vram/kimi-k2?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. 快速选型建议（单节点 TP=8）

- **选 8× H100（640 GB）**：适合 1T 以内任意模型的 **INT4/AWQ** 部署、480B 以内模型的 **FP8** 部署（Llama 3.1 405B、Llama 4 Maverick、Qwen3-Coder-480B-A35B），以及 235B（Qwen3-235B-A22B）的 **FP16** 部署。
- **选 8× H200（1,128 GB）**：适合在单节点上以 **原生 FP8 + 128K 上下文** 运行 **DeepSeek-R1/V3（671B）** 或 **Kimi K2（1T）**，或以 **全精度 FP16/BF16** 运行 Llama 3.1 405B、Llama 4 Maverick 与 Qwen3-Coder-480B-A35B。
- **选 8× B200（1,536 GB）**：适合在单节点上以 **全精度 FP16/BF16 + 128K 上下文** 运行 **DeepSeek-R1/V3（671B）**（1,418.68 GB），或在 **FP8 671B–1T** 高并发场景下预留超过 **470 GB** 的 KV Cache 余量。

---

## 4. 租卡与计算器入口

- **租用 H100 80GB：** [https://cloudgpu.app/zh/rent-h100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **租用 H200 141GB：** [https://cloudgpu.app/zh/rent-h200](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **租用 B200 192GB：** [https://cloudgpu.app/zh/rent-b200](https://cloudgpu.app/zh/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **在线 GPU 显存计算器（支持 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **计费说明（按分钟计费，1 分钟起，销毁即停止计费）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡库存：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
