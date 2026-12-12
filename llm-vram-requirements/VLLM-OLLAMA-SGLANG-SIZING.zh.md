# vLLM、Ollama 与 SGLang 显存选卡与 OOM 排查指南（2026）

[← 返回中文数据集卡片](./README.zh.md) | [English Version](./VLLM-OLLAMA-SGLANG-SIZING.md) | [在线显存计算器（中文）](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

我们是 **CloudGPU 团队**（[cloudgpu.app](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。以下基准显存数字均直接来自公开数据集 `open_llm_vram_dataset.csv` 与 `open_llm_vram_concurrency_fp8kv.csv`，计算公式与官网 [CloudGPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) 完全一致：

- **模型权重（GB）** = `参数量 × 位宽 ÷ 8`
- **KV Cache（GB）** = 基于官方 `config.json` 的 GQA / MHA / MLA 架构公式
- **运行时开销（GB）** = `1.0 GB + 权重的 5%`

---

## 1. vLLM、SGLang 与 Ollama 的显存分配差异

即使模型权重和上下文长度完全相同，不同推理引擎启动时的显存预留行为也不同：

| 推理引擎 | 默认显存行为 | 核心显存控制参数 | 常见余量实践 |
|---|---|---|---|
| **vLLM** | 启动时按比例预分配整卡显存给 PagedAttention KV Cache 池（默认 `0.90`）。 | `--gpu-memory-utilization`、`--max-model-len`、`--max-num-seqs`、`--kv-cache-dtype fp8`、`--enforce-eager` | 遇到 CUDA graph OOM 或共享 GPU 时降至 `0.85`；按实际业务收紧 `--max-model-len`。 |
| **SGLang** | 按静态比例预留空闲显存给 RadixAttention KV Cache（默认约 `0.88–0.90`）。 | `--mem-fraction-static`、`--context-length`、`--kv-cache-dtype fp8_e5m2`、`--disable-cuda-graph` | 长上下文或高并发时将 `--mem-fraction-static` 调至 `0.80–0.85`。 |
| **Ollama (llama.cpp)** | 按 `num_ctx`（未覆写时常为 `2048`/`4096`）与 `OLLAMA_NUM_PARALLEL` 动态分配。 | `OLLAMA_MAX_LOADED_MODELS`、`OLLAMA_NUM_PARALLEL`、`OLLAMA_FLASH_ATTENTION=1`、`OLLAMA_KV_CACHE_TYPE=q8_0` | 在 24 GB / 48 GB 显卡上将 `num_ctx` 调到 `32K`/`128K` 时注意静默 CPU 卸载掉速。 |

---

## 2. 按模型、上下文与并发的参考显存预算

### 单并发基准（`concurrency = 1`，FP16 KV Cache）

| 模型 | 精度 | 8K 总显存 (GB) | 32K 总显存 (GB) | 128K 总显存 (GB) | 专属显存拆解页 |
|---|---|---:|---:|---:|---|
| **Llama 3.1 8B** | FP16 / BF16 | **18.86** | **21.86** | **33.86** | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Llama 3.1 8B** | INT4 / Q4 | **6.22** | **9.22** | **21.22** | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen3-14B** | FP8 / INT8 | **17.79** | **21.54** | **36.54** | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Qwen3-14B** | INT4 / Q4 | **10.02** | **13.77** | **28.77** | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Qwen3-32B** | FP16 / BF16 | **71.88** | **77.88** | **101.88** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | FP8 / INT8 | **37.44** | **43.44** | **67.44** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | INT4 / Q4 | **20.22** | **26.22** | **50.22** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Llama 3.3 70B** | FP8 / INT8 | **77.63** | **85.13** | **115.13** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Llama 3.3 70B** | INT4 / Q4 | **40.56** | **48.06** | **78.06** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **DeepSeek-R1 (671B MoE)** | FP8 / INT8 | **706.09** | **707.69** | **714.13** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | INT4 / Q4 | **353.81** | **355.42** | **361.85** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |

### 4 并发对比（`concurrency = 4`）：FP16 KV Cache vs FP8 KV Cache

| 模型（INT4 / Q4 权重） | 上下文 | 并发 | FP16 KV (GB) | FP16 KV 总显存 (GB) | FP8 KV (GB) | FP8 KV 总显存 (GB) | 节省显存 (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3-32B** | 32K | 4 | 32.00 | **50.22** | 16.00 | **34.22** | **16.00** |
| **Qwen3-32B** | 128K | 4 | 128.00 | **146.22** | 64.00 | **82.22** | **64.00** |
| **Llama 3.3 70B** | 32K | 4 | 40.00 | **78.06** | 20.00 | **58.06** | **20.00** |
| **Llama 3.3 70B** | 128K | 4 | 160.00 | **198.06** | 80.00 | **118.06** | **80.00** |

---

## 3. 常见 OOM 场景与直接排查方案

### 为什么 24 GB 显卡跑 vLLM + Qwen3-32B INT4 会启动即 OOM？
- **8K 上下文**下 Qwen3-32B INT4 仅需 **20.22 GB**（可装 24 GB RTX 4090）；但若未传 `--max-model-len 8192`，vLLM 会按原生 `max_position_embeddings`（32K+）预分配，32K 基准立刻跳到 **26.22 GB** 导致启动 OOM。
- **修复：** 在 24 GB 显卡传 `--max-model-len 8192 --gpu-memory-utilization 0.88`，或升级 32 GB RTX 5090 / 48 GB L40S。

### 为什么 Llama 3.3 70B INT4 在单张 48 GB L40S 上 8K 能跑、32K 会炸？
- **8K** 需 **40.56 GB**（余量 7.44 GB）；**32K** 下 KV Cache 放大 4 倍至 `10.00 GB`，总显存 **48.06 GB** 刚超 48 GB。
- **修复：** 限制 `--max-model-len 16384`、开启 FP8 KV（vLLM `--kv-cache-dtype fp8` / Ollama `OLLAMA_KV_CACHE_TYPE=q8_0`），或改用 80 GB 显卡（A100 80GB / H100）。

### 为什么 Ollama 把 `num_ctx` 调高后突然变慢？
- Ollama 超出显存后不会像 vLLM 那样立刻报错，而是静默将部分层卸载到系统内存/CPU。例如 **Qwen3-14B INT4** 在 32K 下仅 **13.77 GB**（装得进 24 GB），调到 128K 后达 **28.77 GB** 触发 CPU 卸载。
- **修复：** 开启 `OLLAMA_FLASH_ATTENTION=1` 与 `OLLAMA_KV_CACHE_TYPE=q8_0`，或先在 [CloudGPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) 核对上下文预算。

---

## 4. 在 CloudGPU 部署 vLLM / Ollama

CloudGPU 支持**按分钟计费（1 分钟起，销毁即停止计费）**。实时价格见 [/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)，实时可用库存以 [/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) 为准：
- [vLLM 模板](https://cloudgpu.app/templates/vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [Ollama 模板](https://cloudgpu.app/templates/ollama?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
