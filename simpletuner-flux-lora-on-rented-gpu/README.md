# SimpleTuner FLUX LoRA Training on a Rented GPU

> Disclosure: We're the CloudGPU team. This guide uses [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)) as the reference rented GPU environment, and the commands work on any single-GPU Linux instance with CUDA and PyTorch.

SimpleTuner separates latent/text-embedding pre-computation from the diffusion training loop, which keeps FLUX LoRA training memory predictable and makes multi-aspect-ratio datasets fast to iterate on.

## 1. VRAM Planning

| Training mode | Precision / quantization | Typical VRAM | Notes |
| --- | --- | --- | --- |
| FLUX LoRA (nf4 / int8 base, gradient checkpointing) | `int8-quanto` + `bf16` LoRA | 16–24 GB | Pre-compute VAE latents and T5/CLIP embeddings first so encoders are unloaded during training |
| FLUX LoRA (bf16 base, batch size 1–2) | `bf16` | 32–48 GB | Faster step time, higher validation throughput |
| FLUX LoRA (bf16 base, larger batch / 1024px+ buckets) | `bf16` | 80 GB | Comfortable headroom for larger batch sizes and frequent validation |

Check current GPU options on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) or estimate memory budgets with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Environment Setup

```bash
git clone --branch release https://github.com/bghira/SimpleTuner.git
cd SimpleTuner

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -U poetry
poetry config virtualenvs.create false
poetry install --no-root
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

Place training images and matching `.txt` captions in a dataset folder:

```text
datasets/subject_01/
├── 0001.png
├── 0001.txt
├── 0002.png
└── 0002.txt
```

Create `config/multidatabackend.json`:

```json
[
  {
    "id": "subject-local",
    "type": "local",
    "crop": true,
    "crop_aspect": "square",
    "crop_style": "center",
    "resolution": 1024,
    "minimum_image_size": 512,
    "maximum_image_size": 1024,
    "target_downsample_size": 1024,
    "resolution_type": "pixel_area",
    "cache_dir_vae": "cache/vae/subject_01",
    "instance_data_dir": "datasets/subject_01",
    "caption_strategy": "textfile",
    "metadata_backend": "discovery",
    "repeats": 2
  },
  {
    "id": "text-embeds",
    "type": "local",
    "dataset_type": "text_embeds",
    "default": true,
    "cache_dir": "cache/text/subject_01"
  }
]
```

## 4. Training Config (`config/config.json`)

For a 24 GB GPU, use quantized base weights (`int8-quanto`) with gradient checkpointing and cached embeddings:

```json
{
  "--resume_from_checkpoint": "latest",
  "--data_backend_config": "config/multidatabackend.json",
  "--aspect_bucket_rounding": 2,
  "--seed": 42,
  "--minimum_resolution": 0,
  "--output_dir": "output/flux-lora-subject01",
  "--lora_type": "standard",
  "--lora_rank": 16,
  "--lora_alpha": 16,
  "--model_type": "lora",
  "--model_family": "flux",
  "--pretrained_model_name_or_path": "black-forest-labs/FLUX.1-dev",
  "--train_batch_size": 1,
  "--gradient_accumulation_steps": 4,
  "--gradient_checkpointing": "true",
  "--mixed_precision": "bf16",
  "--base_model_precision": "int8-quanto",
  "--text_encoder_1_precision": "int8-quanto",
  "--text_encoder_2_precision": "int8-quanto",
  "--optimizer": "adamw_bf16",
  "--learning_rate": "1e-4",
  "--lr_scheduler": "constant_with_warmup",
  "--lr_warmup_steps": 100,
  "--max_train_steps": 1500,
  "--checkpointing_steps": 250,
  "--checkpoints_total_limit": 4,
  "--validation_steps": 250,
  "--validation_prompt": "a studio portrait of sks_subject in natural window light",
  "--validation_resolution": "1024x1024",
  "--validation_num_inference_steps": 20,
  "--validation_guidance": 3.5,
  "--flux_guidance_value": 1.0,
  "--report_to": "none"
}
```

> Tip: On a 48 GB or 80 GB GPU, you can set `--base_model_precision` to `"no_change"` (full `bf16`) and increase `--train_batch_size` to `2` or `4`.

## 5. Run Training and Monitor GPU Usage

Launch training inside `tmux` so an SSH disconnect does not interrupt the run:

```bash
tmux new -s simpletuner
source .venv/bin/activate
./train.sh
```

In a second terminal, watch VRAM and utilization:

```bash
watch -n 2 nvidia-smi
```

SimpleTuner will:
1. Pre-compute and cache VAE latents under `cache/vae/subject_01`.
2. Pre-compute and cache CLIP/T5 text embeddings under `cache/text/subject_01`.
3. Unload the encoders and run the LoRA training loop, writing checkpoints to `output/flux-lora-subject01/checkpoint-*`.

## 6. Export and Smoke-Test the LoRA

When training finishes, copy the final `pytorch_lora_weights.safetensors` out of `output/flux-lora-subject01` before destroying the instance:

```bash
scp -P <SSH_PORT> root@<INSTANCE_IP>:~/SimpleTuner/output/flux-lora-subject01/pytorch_lora_weights.safetensors ./flux_subject01_lora.safetensors
```

## 7. Common Pitfalls

- **OOM during validation**: Set `--validation_resolution` to `"768x768"` or `"1024x1024"` and keep `--validation_num_inference_steps` at `15–20`.
- **Stale cache after editing captions**: Delete `cache/text/subject_01` before restarting `./train.sh` so updated `.txt` captions are re-encoded.
- **Overfitting on small datasets**: Start with `--lora_rank 16`, `--learning_rate 1e-4`, and inspect validation images every `250` steps; stop early once subject fidelity stabilizes.

## 8. Clean Up

Once your `.safetensors` weights are safely downloaded, destroy the rented GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
