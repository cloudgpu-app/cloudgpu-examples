# LoRA & QLoRA Fine-Tuning VRAM Guide (24 GB / 48 GB / 80 GB GPUs)

[Back to Dataset README](./README.md) | [Multi-GPU Guide](./MULTI-GPU-GUIDE.md) | [Quantization VRAM Guide](./QUANTIZATION-VRAM-GUIDE.md) | [Max Context by GPU](./MAX-CONTEXT-BY-GPU.md) | [MoE VRAM Guide](./MOE-VRAM-GUIDE.md) | [Interactive VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

We are the **CloudGPU team** (`https://cloudgpu.app`). Fine-tuning an open-weight LLM uses more GPU memory than inference because training must store **gradients, optimizer states, and activations** in addition to the base model weights.

**Direct rule:**
- **QLoRA (4-bit NF4 base weights + BF16 LoRA adapters, gradient checkpointing on):** Base weights match the **INT4/Q4** column of the CloudGPU VRAM dataset (`params_b × 4 ÷ 8`), plus trainable adapter weights/gradients/optimizer states and activation memory. A practical planning budget is **~1.4× to 1.8× of the 4-bit weight size + 4–6 GB** for 2K–4K sequence lengths (micro-batch size 1–2).
- **LoRA (BF16/FP16 base weights + BF16 LoRA adapters, gradient checkpointing on):** Base weights match the **FP16/BF16** column (`params_b × 16 ÷ 8`), plus adapter optimizer states and activations. A practical planning budget is **~1.2× to 1.4× of the 16-bit weight size + 4–8 GB** for 2K–4K sequence lengths.
- **Full-parameter BF16 fine-tuning (AdamW):** Requires weights + gradients + FP32 master weights & optimizer states (~**16–18 bytes per parameter**, or ~**8×–9×** the BF16 weight size) before activations, which quickly requires multi-GPU nodes.

All base weight and 8K inference figures below come directly from the **CloudGPU Open-Weight LLM VRAM Requirements Dataset (v1.6.x)** (`open_llm_vram_dataset.csv`), derived from official Hugging Face `config.json` metadata.

---

## Popular Fine-Tuning Models: Inference vs. QLoRA & LoRA GPU Sizing

| Model | Params | 4-bit Weights (Dataset) | 16-bit Weights (Dataset) | Typical Single-GPU Fit: QLoRA (4-bit, grad ckpt) | Typical Single-GPU Fit: LoRA (BF16, grad ckpt) | Dedicated VRAM Page |
|---|---:|---:|---:|---|---|---|
| **Llama 3.1 8B** | 8.03B | 4.01 GB | 16.06 GB | 1× RTX 4090 (24 GB) | 1× RTX 4090 (24 GB) / RTX 5090 (32 GB) | [cloudgpu.app/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-8B** | 8.20B | 4.10 GB | 16.40 GB | 1× RTX 4090 (24 GB) | 1× RTX 4090 (24 GB) / RTX 5090 (32 GB) | [cloudgpu.app/vram/qwen3-8b](https://cloudgpu.app/vram/qwen3-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | 14.80B | 7.40 GB | 29.60 GB | 1× RTX 4090 (24 GB) | 1× L40S (48 GB) | [cloudgpu.app/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Small 3.1 24B** | 24.00B | 12.00 GB | 48.00 GB | 1× RTX 4090 (24 GB) / RTX 5090 (32 GB) | 1× A100 80GB / H100 (80 GB) | [cloudgpu.app/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** | 27.40B | 13.70 GB | 54.80 GB | 1× RTX 5090 (32 GB) / L40S (48 GB) | 1× A100 80GB / H100 (80 GB) | [cloudgpu.app/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | 32.80B | 16.40 GB | 65.60 GB | 1× RTX 5090 (32 GB) / L40S (48 GB) | 1× A100 80GB / H100 (80 GB) | [cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** | 70.60B | 35.30 GB | 141.20 GB | 1× L40S (48 GB) / A100 80GB | 2× H100 (160 GB) / 2× H200 (282 GB) | [cloudgpu.app/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B** | 72.70B | 36.35 GB | 145.40 GB | 1× L40S (48 GB) / A100 80GB | 2× H100 (160 GB) / 2× H200 (282 GB) | [cloudgpu.app/vram/qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

*Note: Exact training memory depends on sequence length, micro-batch size, LoRA rank (`r`), target modules, optimizer (paged AdamW 8-bit vs. standard AdamW), and whether FlashAttention-2 and gradient checkpointing are enabled.*

---

## Frequently Asked Questions (Direct Answers)

### Can I fine-tune Llama 3.3 70B on a single 48 GB or 80 GB GPU?
**Yes, with QLoRA (4-bit NF4 + gradient checkpointing + paged 8-bit AdamW):**
- **Base weights (from dataset):** `35.30 GB` in 4-bit (`70.6B × 4 ÷ 8`).
- **48 GB GPU ([L40S 48GB](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** Fits at short-to-moderate sequence lengths (`1K–2K` tokens, micro-batch size 1) with tight headroom (`~12.7 GB` left for adapters, activations, and CUDA overhead).
- **80 GB GPU ([A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) or [H100 80GB](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** Recommended for `4K–8K` sequence lengths or larger micro-batch sizes without OOM risk.
- **BF16 LoRA (16-bit base weights):** Base weights alone are `141.20 GB`, so BF16 LoRA requires **2× 80 GB GPUs** (with FSDP/DeepSpeed ZeRO-3) or **2× [H200 (141 GB)](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)**.
- Inference breakdown: [cloudgpu.app/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### What GPU do I need to fine-tune Qwen3-32B with LoRA or QLoRA?
- **QLoRA (4-bit):** Base weights are `16.40 GB` (`32.8B × 4 ÷ 8`). Fits on **1× [RTX 5090 (32 GB)](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)** or **1× [L40S (48 GB)](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)** with comfortable activation headroom for 4K context.
- **BF16 LoRA (16-bit):** Base weights are `65.60 GB`, leaving ~`14.4 GB` on an **80 GB GPU** ([A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100 80GB](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4))—enough for BF16 LoRA with gradient checkpointing at moderate sequence lengths.
- Inference breakdown: [cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### How much VRAM does QLoRA fine-tuning need for an 8B model (Llama 3.1 8B / Qwen3-8B)?
- **QLoRA (4-bit):** Base weights are `4.01 GB` (Llama 3.1 8B) to `4.10 GB` (Qwen3-8B). Even with activations and optimizer states, total VRAM stays well under **12–16 GB**, fitting easily on **1× [RTX 4090 (24 GB)](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)**.
- **BF16 LoRA (16-bit):** Base weights are `16.06–16.40 GB`, which fits on **1× RTX 4090 (24 GB)** with gradient checkpointing at `2K–4K` sequence lengths, or **1× [RTX 5090 (32 GB)](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)** for longer sequences.

---

## Renting GPUs for LoRA / QLoRA Fine-Tuning on CloudGPU

CloudGPU offers **per-minute billing (1-minute minimum, billing stops when destroyed)** across 24 GB to 192 GB GPUs:
- **LoRA Fine-Tuning Guide & GPU Options:** [https://cloudgpu.app/rent-gpu-for-lora-fine-tuning](https://cloudgpu.app/rent-gpu-for-lora-fine-tuning?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Interactive VRAM Calculator:** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing:** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)
