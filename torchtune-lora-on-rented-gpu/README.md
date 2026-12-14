# Fine-Tune LLMs with PyTorch torchtune on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

**torchtune** is PyTorch's native library for LLM fine-tuning with clean, hackable recipes for LoRA, QLoRA, DPO, and full fine-tuning. This guide shows how to run a single-GPU QLoRA or LoRA fine-tuning recipe on a rented GPU.

---

## 1. GPU & VRAM Requirements

| Base Model | Recipe | Suggested GPU |
| :--- | :--- | :--- |
| 3B – 8B | `qlora_single_device` / `lora_single_device` | Single 24 GB GPU (e.g., RTX 4090) |
| 14B – 32B | `qlora_single_device` | Single 48 GB (L40S) or 80 GB (H100) GPU |
| 70B | `lora_distributed` (FSDP2) | 2× or 4× 80 GB GPUs (H100) |

Check live GPU availability and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) or launch directly from [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see `/pricing`).

---

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision torchao torchtune
```

Verify the `tune` CLI is available:

```bash
tune ls
```

---

## 3. Download a Base Model

```bash
tune download Qwen/Qwen2.5-7B-Instruct \
  --output-dir ./models/qwen25-7b-instruct
```

---

## 4. Run Single-GPU QLoRA Fine-Tuning

Start from a built-in recipe and override paths and batch settings on the command line:

```bash
tune run lora_finetune_single_device \
  --config qwen2_5/7B_qlora_single_device \
  checkpointer.checkpoint_dir=./models/qwen25-7b-instruct \
  tokenizer.path=./models/qwen25-7b-instruct/vocab.json \
  tokenizer.merges_file=./models/qwen25-7b-instruct/merges.txt \
  output_dir=./outputs/qwen25-7b-qlora \
  batch_size=2 \
  gradient_accumulation_steps=4 \
  epochs=1 \
  enable_activation_checkpointing=True
```

To customize the recipe YAML directly before running:

```bash
tune cp qwen2_5/7B_qlora_single_device ./my_qlora.yaml
# edit ./my_qlora.yaml (dataset, learning rate, lora_rank, etc.)
tune run lora_finetune_single_device --config ./my_qlora.yaml
```

---

## 5. Multi-GPU Distributed LoRA (Optional)

On a 2-GPU or 4-GPU instance, switch to the distributed recipe with `--nproc_per_node`:

```bash
tune run --nproc_per_node 2 lora_finetune_distributed \
  --config qwen2_5/7B_lora \
  checkpointer.checkpoint_dir=./models/qwen25-7b-instruct \
  output_dir=./outputs/qwen25-7b-lora-2gpu
```

---

## 6. Quick Troubleshooting

- **OOM on a 24 GB GPU**: Keep `enable_activation_checkpointing=True`, set `batch_size=1`, and increase `gradient_accumulation_steps=8`, or lower `tokenizer.max_seq_len=2048`.
- **Slow first step**: `compile=True` triggers `torch.compile` graph capture on the first step; disable with `compile=False` for short debug runs.
- **Checkpoint persistence**: Upload `./outputs/qwen25-7b-qlora` to Hugging Face or external object storage before destroying the instance.

---

## Clean Up

When training finishes and your checkpoints are backed up, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
