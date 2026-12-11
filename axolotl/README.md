# Running Axolotl LoRA / QLoRA Fine-Tuning on CloudGPU

We're the CloudGPU team. This guide shows how to run [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) LoRA and QLoRA fine-tuning on a rented CloudGPU instance, estimate VRAM before launching, and merge/serve the fine-tuned model.

- GPU VRAM calculator (inference, LoRA, QLoRA & full fine-tuning): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)
- LoRA fine-tuning GPU rental: [Rent GPU for LoRA Fine-Tuning](https://cloudgpu.app/rent-gpu-for-lora-fine-tuning?utm_source=github&utm_medium=github&utm_campaign=v4)
- Live GPU inventory & pricing (per-minute billing, 1-minute minimum, stops when destroyed): [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4) · [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)

## Step 1: Estimate VRAM and Launch a GPU

Check how much VRAM your base model, quantization (4-bit QLoRA vs. 16-bit LoRA), sequence length, and batch size require using the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).

Check live GPU availability at [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4) and launch a PyTorch / CUDA instance. Billing is per minute, 1-minute minimum, and stops when the instance is destroyed (see [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)).

## Step 2: Install Axolotl

SSH into your CloudGPU instance and install Axolotl:

```bash
pip install -U packaging setuptools wheel ninja
pip install --no-build-isolation axolotl
```

Verify GPU visibility:

```bash
nvidia-smi
axolotl --help
```

## Step 3: Run a QLoRA SFT Job

Create `qwen3_qlora.yaml`:

```yaml
base_model: Qwen/Qwen3-8B
load_in_4bit: true
adapter: qlora
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
lora_target_linear: true

datasets:
  - path: yahma/alpaca-cleaned
    type: alpaca

sequence_len: 2048
sample_packing: true
pad_to_sequence_len: true

micro_batch_size: 2
gradient_accumulation_steps: 4
num_epochs: 1
optimizer: paged_adamw_8bit
lr_scheduler: cosine
learning_rate: 0.0002
bf16: auto
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false

output_dir: ./outputs/qwen3-8b-qlora
logging_steps: 10
```

Preprocess and train:

```bash
axolotl preprocess qwen3_qlora.yaml
axolotl train qwen3_qlora.yaml
```

## Step 4: Merge LoRA Weights for Serving

Merge the trained adapter back into the base model:

```bash
axolotl merge-lora qwen3_qlora.yaml --lora-model-dir ./outputs/qwen3-8b-qlora
```

You can then serve the merged checkpoint with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) on CloudGPU.

## Notes

- Upload checkpoints or merged weights to Hugging Face or persistent storage before destroying the instance.
- Remember to destroy your rented GPU instance when finished so per-minute billing stops.
