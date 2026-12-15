# `ai-toolkit` FLUX LoRA Training on a Rented GPU

We're the CloudGPU team. This guide shows how to train a FLUX LoRA using `ostris/ai-toolkit` on a rented 24 GB+ GPU instance with quantized base weights (`quantize: true`) and periodic sample image checks.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## 1. Install `ai-toolkit`

```bash
git clone https://github.com/ostris/ai-toolkit.git
cd ai-toolkit
git submodule update --init --recursive
python3 -m venv venv && source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

If your base checkpoint requires Hugging Face authentication, export `HF_TOKEN` before launching:

```bash
export HF_TOKEN=hf_your_token_here
```

## 2. Prepare a small dataset

Place 15–30 images and matching `.txt` caption files in `./dataset/`:

```text
dataset/
  img_01.jpg
  img_01.txt
  img_02.jpg
  img_02.txt
```

## 3. Create a minimal training config (`config/my_flux_lora.yaml`)

```yaml
job: extension
config:
  name: "my_flux_lora_v1"
  process:
    - type: "sd_trainer"
      training_folder: "output"
      device: "cuda:0"
      trigger_word: "sks_obj"
      network:
        type: "lora"
        linear: 16
        linear_alpha: 16
      save:
        dtype: float16
        save_every: 250
        max_step_saves_to_keep: 4
      datasets:
        - folder_path: "./dataset"
          caption_ext: "txt"
          resolution: [512, 768, 1024]
      train:
        batch_size: 1
        steps: 1500
        gradient_accumulation_steps: 1
        train_unet: true
        train_text_encoder: false
        gradient_checkpointing: true
        noise_scheduler: "flowmatch"
        optimizer: "adamw8bit"
        lr: 1e-4
        dtype: bf16
      model:
        name_or_path: "black-forest-labs/FLUX.1-dev"
        is_flux: true
        quantize: true
      sample:
        sampler: "flowmatch"
        sample_every: 250
        width: 1024
        height: 1024
        prompts:
          - "sks_obj on a wooden studio desk, soft natural lighting"
        seed: 42
        guidance_scale: 3.5
        sample_steps: 20
```

## 4. Run training and download checkpoints

```bash
python3 run.py config/my_flux_lora.yaml
```

Inspect generated samples in `output/my_flux_lora_v1/samples/` and copy the `.safetensors` LoRA files off the instance before destroying it.

## Cleanup

Destroy the instance when finished so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
