# CUDA Out-of-Memory (OOM) Troubleshooting Guide for LLM Inference & Fine-Tuning (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache & FP8 KV Guide](./KV-CACHE-VRAM-GUIDE.md) | [vLLM / Ollama / SGLang Sizing](./VLLM-OLLAMA-SGLANG-SIZING.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). Most `torch.cuda.OutOfMemoryError` or vLLM `No available memory for the cache blocks` errors happen for one of four predictable reasons: **default max context too high**, **FP16 KV cache under concurrency**, **wrong weight precision**, or **missing multi-GPU tensor parallelism**.

All VRAM figures below come directly from our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`) using the reproducible formula: `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`.

---

## 1. Quick OOM Symptom → Root Cause → Fix Matrix

| Error / Symptom | Most Common Cause | Immediate Flag / Config Fix | When to Step Up GPU Tier |
|---|---|---|---|
| `CUDA out of memory` right at model load | Weights + runtime overhead exceed single GPU VRAM (e.g., Llama 3.3 70B FP8 = **75.13 GB** base on 48 GB card) | Switch from FP16 → FP8/INT8 or INT4/AWQ/GPTQ (`--quantization awq_marlin` / `fp8`) | If INT4 weights + overhead still exceed card VRAM (e.g., DeepSeek-R1 INT4 = **353.81 GB** → 8× 48GB / 8× 80GB) |
| vLLM `ValueError: The model's max seq len (131072) is larger than the maximum number of tokens that can be stored in KV cache` | Default `--max-model-len` tries to reserve 128K KV cache on a 24 GB–48 GB card | Cap `--max-model-len 16384` or `32768`, and enable `--kv-cache-dtype fp8` | If workload genuinely needs 128K full context (e.g., Gemma 3 27B INT4 128K = **77.39 GB** → [80 GB A100/H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
| OOM only when 3–4 users send prompts simultaneously | Concurrent KV cache multiplies linearly with batch size (e.g., Qwen3-14B INT4 at 32K, concurrency=4 = **28.77 GB** FP16 KV) | Enable `--kv-cache-dtype fp8` (drops Qwen3-14B to **18.77 GB**), lower `--max-num-seqs`, or set `--gpu-memory-utilization 0.90` | When FP8 KV + target concurrency still exceeds card VRAM → move from 24 GB to [48 GB L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) or [80 GB H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| OOM during QLoRA / LoRA fine-tuning | Large `micro_batch_size`, long `seq_len`, or disabled gradient checkpointing | Set `gradient_checkpointing=True`, `per_device_train_batch_size=1`, `optim="paged_adamw_8bit"`, FlashAttention-2 | 70B–72B QLoRA needs ~46–56 GB → [80 GB A100/H100](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4); BF16 LoRA 70B needs multi-GPU |

---

## 2. Exact Engine Flags to Stop OOM Without Changing Hardware

### vLLM
```bash
vllm serve <model_id> \
  --max-model-len 32768 \
  --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 4
```
- **Why it works:** `--kv-cache-dtype fp8` cuts KV cache VRAM by **50%** (e.g., Llama 3.3 70B at 128K drops from **78.06 GB** to **58.06 GB**; Qwen3-14B at 32K concurrency=4 drops from **28.77 GB** to **18.77 GB**).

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
- **Why it works:** `OLLAMA_FLASH_ATTENTION=1` + `OLLAMA_KV_CACHE_TYPE=q8_0` halves KV cache memory compared to FP16, preventing silent CPU layer offloading on 24 GB cards ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)).

---

## 3. Verify Your Exact Headroom Before Deploying

- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU Rental Tiers:** [RTX 4090 (24GB)](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090 (32GB)](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S (48GB)](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 (80GB)](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 (141GB)](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 (192GB)](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
