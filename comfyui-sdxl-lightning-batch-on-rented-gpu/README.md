# ComfyUI SDXL-Lightning 4-Step Batch Generation on a Rented GPU

We're the CloudGPU team. This guide shows how to configure 4-step SDXL-Lightning (either full checkpoint or LoRA) in ComfyUI on a rented GPU instance for high-throughput batch image generation.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## 1. Directory layout

```text
ComfyUI/
  models/
    checkpoints/
      sd_xl_base_1.0.safetensors
    loras/
      sdxl_lightning_4step_lora.safetensors
```

## 2. Launch ComfyUI

```bash
python3 main.py --listen 0.0.0.0 --port 8188 --normalvram
```

## 3. Recommended sampler settings for 4-step distillation

Using standard 20-step CFG settings with a 4-step distilled LoRA produces over-saturated artifacts. Configure `KSampler` as follows:

| Parameter | Value |
| --- | --- |
| `steps` | `4` (or `8` for the 8-step LoRA) |
| `cfg` | `1.0`–`2.0` |
| `sampler_name` | `euler` |
| `scheduler` | `sgm_uniform` |
| `resolution` | `1024x1024` (or SDXL aspect ratios such as `1152x896`, `896x1152`) |

## 4. Batch throughput tips

- Set `batch_size` to `4` in `Empty Latent Image` on 24 GB+ VRAM GPUs to saturate GPU compute.
- Combine with ComfyUI's headless `/prompt` API to queue hundreds of prompts unattended, then download `ComfyUI/output/` when done.

## Cleanup

Destroy the instance when finished so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
