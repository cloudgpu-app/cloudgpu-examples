# Multi-GPU LLM VRAM Planning Guide (2× / 4× / 8× Tensor Parallelism)

Maintained by the **CloudGPU team** ([https://cloudgpu.app](https://cloudgpu.app)). All numbers below are generated directly from [`open_llm_vram_multi_gpu.csv`](./open_llm_vram_multi_gpu.csv) (`v1.5.0`) using the exact same formula as the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`32K` context length, `concurrency = 1`, FP16 KV cache):

- **Weights (GB)** = `params_b × bits_per_param ÷ 8`
- **KV Cache (GB)** = architecture-specific GQA / MHA / MLA formula from official Hugging Face `config.json`
- **Runtime Overhead (GB)** = `1.0 GB + 5% × Weights`
- **Minimum GPU Count** = smallest power-of-two tensor-parallel configuration (`1`, `2`, `4`, `8`) whose combined VRAM covers `total_vram_gb` (or `>8` when multi-node is required).

---

## Multi-GPU VRAM Matrix: Flagship Open-Weight LLMs (32K Context, Concurrency = 1)

| Model | Precision | Total VRAM (GB) | RTX 4090 (24 GB) | RTX 5090 (32 GB) | L40S (48 GB) | H100 (80 GB) | H200 (141 GB) | B200 (192 GB) | Dedicated VRAM Page |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **DeepSeek-R1 (671B MoE)** | FP16 / BF16 | **1412.24** | >8 | >8 | >8 | >8 | >8 | **8×** | [cloudgpu.app/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | FP8 / INT8 | **707.69** | >8 | >8 | >8 | >8 | **8×** | **4×** | [cloudgpu.app/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | INT4 / Q4 | **355.42** | >8 | >8 | **8×** | **8×** | **4×** | **2×** | [cloudgpu.app/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Llama 3.1 405B** | FP16 / BF16 | **867.25** | >8 | >8 | >8 | >8 | **8×** | **8×** | [cloudgpu.app/vram/llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b) |
| **Llama 3.1 405B** | FP8 / INT8 | **442.00** | >8 | >8 | >8 | **8×** | **4×** | **4×** | [cloudgpu.app/vram/llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b) |
| **Llama 3.1 405B** | INT4 / Q4 | **229.38** | >8 | **8×** | **8×** | **4×** | **2×** | **2×** | [cloudgpu.app/vram/llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b) |
| **Qwen3-235B-A22B (MoE)** | FP16 / BF16 | **500.38** | >8 | >8 | >8 | **8×** | **4×** | **4×** | [cloudgpu.app/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Qwen3-235B-A22B (MoE)** | FP8 / INT8 | **253.62** | >8 | **8×** | **8×** | **4×** | **2×** | **2×** | [cloudgpu.app/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Qwen3-235B-A22B (MoE)** | INT4 / Q4 | **130.25** | **8×** | **8×** | **4×** | **2×** | **1×** | **1×** | [cloudgpu.app/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **gpt-oss-120b (MoE)** | FP16 / BF16 | **248.53** | >8 | **8×** | **8×** | **4×** | **2×** | **2×** | [cloudgpu.app/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **gpt-oss-120b (MoE)** | FP8 / INT8 | **125.89** | **8×** | **4×** | **4×** | **2×** | **1×** | **1×** | [cloudgpu.app/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **gpt-oss-120b (MoE)** | INT4 / Q4 | **64.57** | **4×** | **4×** | **2×** | **1×** | **1×** | **1×** | [cloudgpu.app/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **Llama 3.3 70B** | FP16 / BF16 | **159.26** | **8×** | **8×** | **4×** | **2×** | **2×** | **1×** | [cloudgpu.app/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Llama 3.3 70B** | FP8 / INT8 | **85.13** | **4×** | **4×** | **2×** | **2×** | **1×** | **1×** | [cloudgpu.app/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Llama 3.3 70B** | INT4 / Q4 | **48.06** | **4×** | **2×** | **2×** | **1×** | **1×** | **1×** | [cloudgpu.app/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen3-32B** | FP16 / BF16 | **77.88** | **4×** | **4×** | **2×** | **1×** | **1×** | **1×** | [cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | FP8 / INT8 | **43.44** | **2×** | **2×** | **1×** | **1×** | **1×** | **1×** | [cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | INT4 / Q4 | **26.22** | **2×** | **1×** | **1×** | **1×** | **1×** | **1×** | [cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |

---

## Direct Answers to Common Multi-GPU Questions

### How many GPUs do I need to run DeepSeek-R1 (671B) at 32K context?
- **FP8 (native weights, ~707.69 GB total):** Requires **8× H200 (1,128 GB)** or **4× B200 (768 GB)**. A single 8× H100 (640 GB) node does not have enough VRAM for FP8 weights plus KV cache and runtime overhead.
- **INT4 / Q4 (~355.42 GB total):** Fits on **8× L40S (384 GB)**, **8× H100 (640 GB)**, **4× H200 (564 GB)**, or **2× B200 (384 GB)**.
- **FP16 / BF16 (~1,412.24 GB total):** Fits on a single **8× B200 (1,536 GB)** node.

### Can 2× RTX 4090 (48 GB) or 2× RTX 5090 (64 GB) run Llama 3.3 70B?
- At **32K context**, **Llama 3.3 70B in INT4** requires **48.06 GB** (`35.30 GB` weights + `10.00 GB` KV cache + `2.76 GB` overhead), which slightly exceeds 2× RTX 4090 (48 GB) unless you reduce context length (for example, at **8K context** it drops to **40.56 GB**, which fits on 2× RTX 4090).
- On **2× RTX 5090 (64 GB)**, Llama 3.3 70B INT4 fits comfortably at 32K context with ~15.94 GB of headroom.
- For **FP8 (~85.13 GB)** or **FP16 (~159.26 GB)** at 32K context, plan for **2× H100 (160 GB)** or **1× H200 (141 GB, FP8)** / **1× B200 (192 GB, FP16)**.

### How many H100 or H200 GPUs do I need for Qwen3-235B-A22B?
- **INT4 (~130.25 GB):** Fits on **1× H200 (141 GB)**, **1× B200 (192 GB)**, or **2× H100 (160 GB)**.
- **FP8 (~253.62 GB):** Fits on **4× H100 (320 GB)**, **2× H200 (282 GB)**, or **2× B200 (384 GB)**.
- **FP16 / BF16 (~500.38 GB):** Fits on **8× H100 (640 GB)**, **4× H200 (564 GB)**, or **4× B200 (768 GB)**.

---

## Explore GPU Configurations on CloudGPU

CloudGPU offers **per-minute billing (1-minute minimum, billing stops when destroyed)**. Check live availability on [/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) and current rates on [/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4):

- [Rent RTX 4090 (24 GB)](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [Rent RTX 5090 (32 GB)](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [Rent L40S (48 GB)](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- [Rent H100 (80 GB)](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [Rent H200 (141 GB)](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [Rent B200 (192 GB)](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
