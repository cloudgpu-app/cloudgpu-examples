# Ollama 与 llama.cpp 的 GGUF Q4 / Q8 / FP16 显存选型指南（2026）

[← 返回中文 README](./README.zh.md) | [在线 GPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [量化显存指南](./QUANTIZATION-VRAM-GUIDE.zh.md) | [推理引擎选卡指南](./VLLM-OLLAMA-SGLANG-SIZING.zh.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app`）。在 **Ollama** 与 **llama.cpp** 中，**Q4**（4-bit GGUF，如 `Q4_K_M`）相比 FP16 可减少约 75% 权重显存，**Q8**（8-bit GGUF，`Q8_0`）则可减少约 50% 权重显存并保持接近 FP16 的输出质量。以下数据全部直接来自我们的 **100 模型开源数据集**（`open_llm_vram_dataset.csv`，单并发，`总显存 = 模型权重 + KV Cache + 1.0 GB + 5% × 模型权重`）。

---

## 1. Q4 / Q8 / FP16 显存需求对比（8K 与 32K 上下文）

| 模型 | Q4 (4-bit) 8K (GB) | Q4 (4-bit) 32K (GB) | Q8 (8-bit) 8K (GB) | Q8 (8-bit) 32K (GB) | FP16 8K (GB) | 推荐单卡（Q4 / Q8） | 专属显存页 |
|---|---|---|---|---|---|---|---|
| **Llama 3.1 8B** | **6.22** | **9.22** | 10.43 | 13.43 | 18.86 | 24GB（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-8B** | **6.43** | **9.80** | 10.73 | 14.11 | 19.34 | 24GB（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | [qwen3-8b](https://cloudgpu.app/vram/qwen3-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | **10.02** | **13.77** | 17.79 | 21.54 | 33.33 | 24GB（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | [qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** | **19.26** | **30.88** | 33.64 | 45.27 | 62.41 | 24GB（Q4 8K）/ 32GB（Q4 32K）/ 48GB（Q8） | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | **20.22** | **26.22** | 37.44 | 43.44 | 71.88 | 24GB（Q4 8K）/ 32GB（Q4 32K）/ 48GB（Q8） | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** | **40.56** | **48.06** | 77.63 | 85.13 | 151.76 | 48GB（[L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)，Q4 8K）/ 80GB（[H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)，Q8 8K） | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. Ollama 与 llama.cpp 实用显存建议

- **留意 Ollama 的 `num_ctx` 上下文设置：** 将上下文从 8K 升至 32K 时，**Gemma 3 27B** 在 Q4 下增加 **+11.62 GB**（`19.26 → 30.88 GB`），**Qwen3-32B** 增加 **+6.00 GB**（`20.22 → 26.22 GB`），两者均从 24GB（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）跨入 32GB（[RTX 5090](https://cloudgpu.app/zh/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）档位。
- **临界显存建议开启 KV Cache 量化：** 设置 `OLLAMA_KV_CACHE_TYPE=q8_0`（或在 `llama-server` 中使用 `-ctk q8_0 -ctv q8_0`）可将 KV Cache 显存减半，使 **Llama 3.3 70B Q4 32K** 稳妥落入单卡 **48 GB（[L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)）** 以内。

---

## 3. 查询任意模型并部署

- **在线 GPU 显存计算器（支持中文等 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **价格与计费（按分钟计费，1 分钟起，销毁即停止计费，价格见官网）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
