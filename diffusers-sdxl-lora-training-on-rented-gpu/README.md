# Diffusers SDXL LoRA Training (`accelerate`) on a Rented GPU

We're the CloudGPU team. This guide shows how to train a custom SDXL LoRA using Hugging Face `diffusers` and `accelerate` on a rented GPU instance, with memory-saving flags so training fits cleanly on a single 24 GB GPU.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## 1. Install training dependencies

```bash
pip install --upgrade diffusers transformers accelerate peft bitsandbytes datasets torchvision
accelerate config default
```

## 2. Prepare a small image + caption dataset

Put your training images and a `metadata.jsonl` file in `./dataset/`:

```text
dataset/
  01.png
  02.png
  metadata.jsonl
```

Example `metadata.jsonl`:

```json
{"file_name": "01.png", "text": "sks_product matte black desk lamp on oak table, studio lighting"}
{"file_name": "02.png", "text": "sks_product matte black desk lamp side profile, soft rim light"}
```

## 3. Run `train_text_to_image_lora_sdxl.py`

Fetch the official training script from `diffusers` and launch with BF16, 8-bit Adam, and gradient checkpointing:

```bash
curl -fsSLO https://raw.githubusercontent.com/huggingface/diffusers/main/examples/text_to_image/train_text_to_image_lora_sdxl.py

accelerate launch train_text_to_image_lora_sdxl.py \
  --pretrained_model_name_or_path="stabilityai/stable-diffusion-xl-base-1.0" \
  --pretrained_vae_model_name_or_path="madebyollin/sdxl-vae-fp16-fix" \
  --train_data_dir="./dataset" \
  --resolution=1024 \
  --center_crop \
  --random_flip \
  --train_batch_size=1 \
  --gradient_accumulation_steps=4 \
  --gradient_checkpointing \
  --use_8bit_adam \
  --mixed_precision="bf16" \
  --rank=16 \
  --learning_rate=1e-4 \
  --lr_scheduler="constant" \
  --max_train_steps=800 \
  --checkpointing_steps=200 \
  --output_dir="./sdxl-lora-out"
```

## 4. Download the trained LoRA before terminating

The output adapter is saved as `./sdxl-lora-out/pytorch_lora_weights.safetensors`. Copy it to your local machine or external storage before destroying the instance.

## Cleanup

Destroy the instance when finished so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
