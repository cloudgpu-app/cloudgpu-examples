# LLM 推理与微调 CUDA OOM（显存溢出）排障与参数调优指南（2026）

[← 返回数据集 README（中文）](./README.zh.md) | [English](./VRAM-OOM-TROUBLESHOOTING-GUIDE.md) | [在线 GPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache / FP8 KV（中文）](./KV-CACHE-VRAM-GUIDE.zh.md) | [推理引擎选卡（中文）](./VLLM-OLLAMA-SGLANG-SIZING.zh.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app`）。绝大多数 `torch.cuda.OutOfMemoryError` 或 vLLM `No available memory for the cache blocks` 报错，都源于以下四个可预测的原因之一：**默认最大上下文过大**、**高并发下 FP16 KV Cache 膨胀**、**权重精度过高**，或**未启用多卡张量并行**。

下方所有显存数值均直接源自我们的 **100 模型开源数据集**（`open_llm_vram_dataset.csv`），采用可复现公式：`总显存 = 模型权重 + KV Cache + 1.0 GB + 5% × 模型权重`。

---

## 1. OOM 报错症状 → 根因 → 立即修复对照表

| 报错 / 症状 | 最常见根因 | 立即生效的参数 / 配置修复 | 何时需要升级显卡档位 |
|---|---|---|---|
| 加载模型瞬间报 `CUDA out of memory` | 权重 + 运行时开销已超过单卡显存（如 Llama 3.3 70B FP8 基础占用 **75.13 GB**，无法装入 48 GB 卡） | 将精度从 FP16 降至 FP8/INT8 或 INT4/AWQ/GPTQ（`--quantization awq_marlin` / `fp8`） | 若 INT4 权重 + 开销仍超单卡（如 DeepSeek-R1 INT4 = **353.81 GB** → 8× 48GB / 8× 80GB） |
| vLLM 报 `max seq len (131072) is larger than the maximum number of tokens that can be stored in KV cache` | 默认 `--max-model-len` 试图在 24 GB–48 GB 卡上直接预留 128K KV Cache | 限制 `--max-model-len 16384` 或 `32768`，并开启 `--kv-cache-dtype fp8` | 业务确实需要完整 128K 上下文（如 Gemma 3 27B INT4 128K = **77.39 GB** → [80 GB A100/H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)） |
| 单人正常，3–4 人并发时触发 OOM | 并发 KV Cache 随批大小线性放大（如 Qwen3-14B INT4 在 32K、4 并发下 FP16 KV 达 **28.77 GB**） | 开启 `--kv-cache-dtype fp8`（Qwen3-14B 降至 **18.77 GB**），调低 `--max-num-seqs`，或设 `--gpu-memory-utilization 0.90` | 开启 FP8 KV 后仍无法满足目标并发 → 从 24 GB 升至 [48 GB L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) 或 [80 GB H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| QLoRA / LoRA 微调期间 OOM | `micro_batch_size` 过大、`seq_len` 过长，或未开启梯度检查点 | 开启 `gradient_checkpointing=True`、`per_device_train_batch_size=1`、`optim="paged_adamw_8bit"`、FlashAttention-2 | 70B–72B QLoRA 约需 ~46–56 GB → [80 GB A100/H100](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)；BF16 LoRA 70B 需多卡 |

---

## 2. 不换硬件即可止住 OOM 的推理引擎参数

### vLLM
```bash
vllm serve <model_id> \
  --max-model-len 32768 \
  --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 4
```
- **原理**：`--kv-cache-dtype fp8` 将 KV Cache 显存直接减半（**省 50%**）。例如 Llama 3.3 70B（128K）总显存由 **78.06 GB** 降至 **58.06 GB**；Qwen3-14B（32K、4 并发）由 **28.77 GB** 降至 **18.77 GB**。

### SGLang
```bash
python3 -m sglang.launch_server \
  --model-path <model_id> \
  --context-length 32768 \
  --kv-cache-dtype fp8_e5m2 \
  --mem-fraction-static 0.88
```

### Ollama
```bash
OLLAMA_FLASH_ATTENTION=1 \
OLLAMA_KV_CACHE_TYPE=q8_0 \
OLLAMA_NUM_PARALLEL=2 \
ollama serve
```
- **原理**：`OLLAMA_FLASH_ATTENTION=1` + `OLLAMA_KV_CACHE_TYPE=q8_0` 相比 FP16 减半 KV Cache 显存，避免在 24 GB 显卡（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）上被静默卸载到 CPU 内存导致速度骤降。

---

## 3. 部署前核对精确显存余量

- **在线 GPU 显存计算器（6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **按档位租用 GPU：** [RTX 4090 (24GB)](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090 (32GB)](https://cloudgpu.app/zh/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S (48GB)](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 (80GB)](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 (141GB)](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 (192GB)](https://cloudgpu.app/zh/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **计费说明（按分钟计费，最低 1 分钟，销毁实例即停止计费 — 价格以定价页为准）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时 GPU 库存与部署：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
