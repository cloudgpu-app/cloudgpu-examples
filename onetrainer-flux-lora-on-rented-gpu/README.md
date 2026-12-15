# OneTrainer Headless FLUX LoRA Training on a Rented GPU

> Disclosure: We're the CloudGPU team. This guide uses [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)) as the reference rented GPU environment, and the commands work on any single-GPU Linux instance with CUDA and PyTorch.

OneTrainer supports full headless CLI training (`scripts/train.py --config-path ...`) with disk-cached latents/embeddings, FP8/NF4 base-model quantization, and layer offloading, making it well suited for reproducible FLUX LoRA runs on a remote GPU over SSH.

## 1. VRAM Planning

| Training mode | Quantization & offload | Typical VRAM | Notes |
| --- | --- | --- | --- |
| FLUX LoRA (NF4 base + gradient checkpointing) | `FLOAT_W8A8` / `NF4` + `OFFLOADED` checkpointing | 16–24 GB | Fits comfortably on a single 24 GB GPU with cached embeddings |
| FLUX LoRA (FP8 base, batch size 1–2) | `FLOAT_8` + standard checkpointing | 24–48 GB | Good balance of step speed and quality |
| FLUX LoRA (BF16 base, larger batch) | `BFLOAT_16` | 48–80 GB | Highest throughput for larger datasets |

Check current GPU options on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) or estimate memory budgets with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Environment Setup

```bash
git clone https://github.com/Nerogar/OneTrainer.git
cd OneTrainer

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Verify CUDA visibility:

```bash
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

If your chosen FLUX checkpoint requires a Hugging Face token, authenticate once:

```bash
huggingface-cli login
```

## 3. Dataset Layout

Place training images and matching `.txt` caption files in a folder:

```text
datasets/style_01/
├── 0001.png
├── 0001.txt
├── 0002.png
└── 0002.txt
```

Create `concepts.json`:

```json
[
  {
    "name": "style_01",
    "path": "datasets/style_01",
    "seed": 42,
    "enabled": true,
    "type": "STANDARD",
    "include_subdirectories": false,
    "image_variations": 1,
    "text_variations": 1,
    "balancing": 1.0,
    "balancing_strategy": "REPEATS",
    "loss_weight": 1.0,
    "image": {
      "enable_crop_jitter": true,
      "enable_random_flip": true,
      "enable_fixed_flip": false,
      "enable_random_rotate": false,
      "enable_random_brightness": false,
      "enable_random_contrast": false,
      "enable_random_saturation": false,
      "enable_random_hue": false
    },
    "text": {
      "prompt_source": "sample",
      "prompt_path": "",
      "enable_tag_shuffling": false,
      "tag_delimiter": ",",
      "keep_tags_count": 1
    }
  }
]
```

## 4. Headless Training Config (`flux_lora_config.json`)

Start from OneTrainer's built-in FLUX LoRA preset (`training_presets/#flux dev lora.json`), copy it, and override paths and memory settings for headless execution:

```bash
cp "training_presets/#flux dev lora.json" flux_lora_config.json
```

Update key fields with a short Python snippet so you do not need to hand-edit the full JSON:

```bash
python3 - <<'PY'
import json

with open("flux_lora_config.json") as f:
    cfg = json.load(f)

cfg["base_model_name"] = "black-forest-labs/FLUX.1-dev"
cfg["output_model_destination"] = "output/flux_style01_lora.safetensors"
cfg["workspace_dir"] = "workspace/flux_style01"
cfg["cache_dir"] = "workspace/flux_style01/cache"
cfg["concept_file_name"] = "concepts.json"
cfg["epochs"] = 20
cfg["batch_size"] = 1
cfg["gradient_accumulation_steps"] = 4
cfg["resolution"] = "1024"
cfg["learning_rate"] = 1e-4
cfg["lora_rank"] = 16
cfg["lora_alpha"] = 16
cfg["transformer_weight_dtype"] = "FLOAT_8"
cfg["text_encoder_weight_dtype"] = "FLOAT_8"
cfg["text_encoder_2_weight_dtype"] = "FLOAT_8"
cfg["gradient_checkpointing"] = "CPU_OFFLOADED"
cfg["cache_latents"] = True
cfg["cache_text_encoder_outputs"] = True
cfg["save_every"] = 5
cfg["save_every_unit"] = "EPOCH"

with open("flux_lora_config.json", "w") as f:
    json.dump(cfg, f, indent=2)

print("Updated flux_lora_config.json")
PY
```

## 5. Run Headless Training in `tmux`

Launch the CLI trainer inside `tmux` so an SSH disconnect does not interrupt the run:

```bash
tmux new -s onetrainer
source venv/bin/activate
python3 scripts/train.py --config-path flux_lora_config.json
```

Monitor VRAM and GPU utilization in another terminal:

```bash
watch -n 2 nvidia-smi
```

## 6. Download the Trained LoRA

Copy the final `.safetensors` file to your local machine before destroying the instance:

```bash
scp -P <SSH_PORT> root@<INSTANCE_IP>:~/OneTrainer/output/flux_style01_lora.safetensors ./
```

## 7. Common Pitfalls

- **OOM during text-encoder caching**: Keep `cache_text_encoder_outputs: true` and `text_encoder_2_weight_dtype: "FLOAT_8"` so T5-XXL is quantized during caching and unloaded before transformer training starts.
- **No display server (`DISPLAY` error)**: Always run `scripts/train.py` rather than `scripts/train_ui.py` on headless Linux instances.
- **Changing captions between runs**: Delete `workspace/flux_style01/cache` before restarting so updated `.txt` captions are re-encoded.

## 8. Clean Up

Once your `.safetensors` weights are downloaded and verified, destroy the rented GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
