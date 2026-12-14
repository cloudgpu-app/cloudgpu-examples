# ComfyUI Wan 2.2 Image-to-Video (FP8) on a Rented GPU

We're the CloudGPU team. This guide shows how to organize Wan 2.2 Image-to-Video (I2V) FP8 weights in ComfyUI on a rented GPU instance, budget VRAM by resolution and frame count, and export clips cleanly.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## 1. Directory layout

Place the Wan 2.2 diffusion model, text encoder, and video VAE in ComfyUI's standard model folders:

```text
ComfyUI/
  models/
    diffusion_models/
      wan2.2_i2v_fp8_e4m3fn.safetensors
    text_encoders/
      umt5_xxl_fp8_e4m3fn_scaled.safetensors
    vae/
      wan_2.1_vae.safetensors
```

## 2. Launch ComfyUI with VRAM-safe defaults

```bash
python3 main.py --listen 0.0.0.0 --port 8188 --normalvram
```

For 16 GB–24 GB GPUs running 720p clips, use `--lowvram` or enable tiled VAE decode (`VAE Decode (Tiled)`) to prevent OOM at the final decode stage.

## 3. Resolution and frame-count budgeting

Video diffusion memory scales with `width * height * frames`:
- **480p (832x480), 49–81 frames**: Practical starting point for fast iteration and prompt testing.
- **720p (1280x720), 81 frames**: Requires noticeably more activation and VAE memory; enable tiled VAE decode and keep `batch_size = 1`.
- **Pipeline tip**: Separate keyframe image generation from I2V video generation into two workflows so you do not keep both an image model and a video model resident in VRAM at the same time.

## 4. Export clips before terminating

Use `SaveVideo` / `VHS_VideoCombine` to write `.mp4` files to `ComfyUI/output/`, verify the rendered clips, and copy them off the instance before destroying it.

## Cleanup

Destroy the instance when finished so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
