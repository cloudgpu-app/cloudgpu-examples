# ComfyUI ControlNet + IP-Adapter Workflow on a Rented GPU

We're the CloudGPU team. This guide shows how to organize ControlNet and IP-Adapter weights in ComfyUI on a rented GPU instance and keep VRAM usage stable when stacking multiple conditioning modules.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## 1. Directory layout

Place base checkpoints, ControlNet models, IP-Adapter weights, and CLIP Vision encoders in ComfyUI's standard directories:

```text
ComfyUI/
  models/
    checkpoints/
      base-model.safetensors
    controlnet/
      controlnet-canny.safetensors
      controlnet-depth.safetensors
    ipadapter/
      ip-adapter-plus.safetensors
    clip_vision/
      CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors
```

## 2. Launch ComfyUI with VRAM headroom

Stacking ControlNet + IP-Adapter + CLIP Vision adds several gigabytes on top of the base diffusion model:

```bash
python3 main.py --listen 0.0.0.0 --port 8188 --normalvram
```

On 16 GB VRAM GPUs, switch to `--lowvram` if you run two ControlNet preprocessors alongside IP-Adapter at `1024x1024` or higher.

## 3. Conditioning tips for cleaner outputs

- **Start/end percentages**: Limit structural ControlNets (Canny / Depth) to `start_percent: 0.0`, `end_percent: 0.75` so late denoising steps can refine fine textures naturally.
- **IP-Adapter weight**: Start around `0.5`–`0.7` and adjust upward only if style/subject transfer is too weak; high weights (`> 0.9`) can override prompt details.
- **Avoid dtype errors**: If hooked or stacked conditioning raises a `Half` vs `BFloat16` mismatch under dynamic VRAM, test `--force-fp16` (or `--force-bf16` on Ada/Hopper GPUs).

## Cleanup

Download your generated images from `ComfyUI/output/`, then destroy the instance so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
