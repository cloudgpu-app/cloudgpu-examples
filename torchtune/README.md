# Running PyTorch torchtune Fine-Tuning on CloudGPU

We're the CloudGPU team. This guide shows how to run [torchtune](https://github.com/pytorch/torchtune) LoRA and QLoRA fine-tuning recipes on a rented CloudGPU instance, estimate VRAM before launching, and serve the fine-tuned checkpoint.

- GPU VRAM calculator (inference, LoRA, QLoRA & full fine-tuning): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)
- LoRA fine-tuning GPU rental: [Rent GPU for LoRA Fine-Tuning](https://cloudgpu.app/rent-gpu-for-lora-fine-tuning?utm_source=github&utm_medium=github&utm_campaign=v4)
- Live GPU inventory & pricing (per-minute billing, 1-minute minimum, stops when destroyed): [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4) · [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)

## Step 1: Estimate VRAM and Launch a GPU

Check how much VRAM your target model, quantization (QLoRA vs. LoRA), sequence length, and batch size require using the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).

Check live GPU availability at [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4) and launch a PyTorch / CUDA instance. Billing is per minute, 1-minute minimum, and stops when the instance is destroyed (see [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)).

## Step 2: Install torchtune

SSH into your CloudGPU instance and install `torchtune`:

```bash
pip install -U torch torchao torchtune
```

Verify GPU visibility and available recipes:

```bash
nvidia-smi
tune ls
```

## Step 3: Download Base Weights and Run a QLoRA Recipe

Download a supported open-weight checkpoint (for example, `Qwen/Qwen2.5-7B-Instruct`):

```bash
tune download Qwen/Qwen2.5-7B-Instruct \
  --output-dir ./models/qwen2.5-7b-instruct
```

Run a single-GPU QLoRA fine-tuning recipe:

```bash
tune run lora_finetune_single_device \
  --config qwen2_5/7B_qlora_single_device \
  checkpointer.checkpoint_dir=./models/qwen2.5-7b-instruct \
  tokenizer.path=./models/qwen2.5-7b-instruct/vocab.json \
  tokenizer.merges_file=./models/qwen2.5-7b-instruct/merges.txt \
  output_dir=./outputs/qwen2.5-7b-qlora \
  epochs=1 \
  batch_size=2 \
  gradient_accumulation_steps=4
```

For multi-GPU instances, switch to `lora_finetune_distributed` with `--nproc_per_node`:

```bash
tune run --nproc_per_node 2 lora_finetune_distributed \
  --config qwen2_5/7B_lora \
  checkpointer.checkpoint_dir=./models/qwen2.5-7b-instruct \
  output_dir=./outputs/qwen2.5-7b-lora-2gpu
```

## Step 4: Serve the Fine-Tuned Checkpoint

`torchtune` writes Hugging Face-compatible safetensors checkpoints when using `FullModelHFCheckpointer`. Once saved, you can deploy the merged checkpoint with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) on CloudGPU.

## Notes

- Upload checkpoints or merged weights to Hugging Face or persistent storage before destroying the instance.
- Remember to destroy your rented GPU instance when finished so per-minute billing stops.
