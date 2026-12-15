# ComfyUI HunyuanVideo (FP8) Workflow on a Rented GPU

We're the CloudGPU team. This guide shows how to place HunyuanVideo FP8 weights, text encoders, and the 3D VAE in ComfyUI on a rented GPU instance and tune VRAM settings for clean video exports.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## 1. Directory layout

Place the diffusion model, dual text encoders, and video VAE in ComfyUI's standard directories:

```text
ComfyUI/
  models/
    diffusion_models/
      hunyuan_video_t2v_720p_fp8_e4m3fn.safetensors
    text_encoders/
      clip_l.safetensors
      llava_llama3_fp8_scaled.safetensors
    vae/
      hunyuan_video_vae_bf16.safetensors
```

## 2. Launch ComfyUI

```bash
python3 main.py --listen 0.0.0.0 --port 8188 --normalvram
```

On 24 GB GPUs rendering 720p clips, use `VAE Decode (Tiled)` with `tile_size: 256` and `overlap: 64` (or launch with `--lowvram`) so the 3D VAE decode does not OOM at the end of sampling.

## 3. Resolution & frame-count budgeting

- **Fast iteration**: `848x480` at `49`–`65` frames (`4 * N + 1`).
- **720p output**: `1280x720` at `73`–`97` frames; keep `batch_size = 1` and enable tiled VAE decode.
- **Guidance**: Use `FluxGuidance` around `6.0` and `20`–`30` sampling steps as a baseline before tuning prompt detail.

## 4. Export clips before terminating

Save rendered `.mp4` files to `ComfyUI/output/` and copy them to your local machine or external storage before terminating the instance.

## Cleanup

Destroy the instance when finished so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
