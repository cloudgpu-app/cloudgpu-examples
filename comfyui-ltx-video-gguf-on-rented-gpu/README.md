# ComfyUI LTX-Video (GGUF) Workflow on a Rented GPU

We're the CloudGPU team. This guide shows how to run quantized LTX-Video GGUF checkpoints in ComfyUI on a rented GPU instance for fast image-to-video and text-to-video iteration.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## 1. Directory layout

Place the quantized LTX-Video GGUF checkpoint and text encoder in ComfyUI's model folders (with the `ComfyUI-GGUF` custom node installed for GGUF loading):

```text
ComfyUI/
  models/
    unet/
      ltx-video-2b-v0.9.5-Q8_0.gguf
    text_encoders/
      t5xxl_fp8_e4m3fn.safetensors
    vae/
      ltx-video-vae.safetensors
```

## 2. Launch ComfyUI

```bash
python3 main.py --listen 0.0.0.0 --port 8188 --normalvram
```

## 3. Resolution & frame-count constraints

LTX-Video requires dimensions and frame counts aligned to its spatiotemporal VAE strides:
- **Width and height**: Multiples of **32** (for example `768x512` or `1280x704`).
- **Frame count**: `8 * N + 1` (for example `49`, `81`, `97`, or `121` frames).
- **VRAM tip**: If you hit OOM at `1280x704` with `121` frames on a 16 GB GPU, drop to `768x512` or switch to `VAE Decode (Tiled)`.

## 4. Export clips before terminating

Write `.mp4` outputs to `ComfyUI/output/` and copy them to local or external storage before destroying the instance.

## Cleanup

Destroy the instance when finished so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
