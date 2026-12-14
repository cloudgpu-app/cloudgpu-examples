# ComfyUI FLUX FP8 + LoRA Workflow on a Rented GPU

We're the CloudGPU team. This guide shows how to place FLUX FP8 weights, text encoders, VAE, and LoRA files in ComfyUI on a rented GPU instance and tune VRAM flags for stable image generation.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## 1. Directory layout for FLUX FP8 + LoRA

Place each component into its expected ComfyUI folder:

```text
ComfyUI/
  models/
    diffusion_models/
      flux1-dev-fp8.safetensors        # or another FLUX FP8 checkpoint
    text_encoders/
      clip_l.safetensors
      t5xxl_fp8_e4m3fn.safetensors
    vae/
      ae.safetensors
    loras/
      my-style-lora.safetensors
```

## 2. Launch ComfyUI with appropriate VRAM flags

- On **24 GB+ VRAM** GPUs, `--normalvram` keeps generation responsive while offloading text encoders cleanly:
  ```bash
  python3 main.py --listen 0.0.0.0 --port 8188 --normalvram
  ```
- On **16 GB VRAM** GPUs, add `--lowvram` if you combine high resolutions (e.g. `1536x1536`) with multiple LoRAs or ControlNet:
  ```bash
  python3 main.py --listen 0.0.0.0 --port 8188 --lowvram
  ```

## 3. Core node chain

1. `Load Diffusion Model` (`weight_dtype: fp8_e4m3fn` or `default`)
2. `DualCLIPLoader` (`clip_l` + `t5xxl_fp8_e4m3fn`, type `flux`)
3. `LoraLoaderModelOnly` (connect between `Load Diffusion Model` and `FluxGuidance` / `SamplerCustomAdvanced`, `strength_model: 0.7–1.0`)
4. `Load VAE` (`ae.safetensors`) -> `VAE Decode` -> `Save Image`

## 4. Troubleshooting dtype mismatches

If you encounter `mat1 and mat2 must have the same dtype` when combining LoRAs or hooked conditioning under dynamic VRAM, test launching with `--force-fp16` (or `--force-bf16` on Ada/Hopper GPUs) to keep tensor dtypes uniform across offload boundaries.

## Cleanup

Download your images from `ComfyUI/output/`, then destroy the instance so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
