# ComfyUI FLUX Kontext Image Editing on a Rented GPU

We're the CloudGPU team. This guide shows how to set up a FLUX Kontext image-editing workflow in ComfyUI on a rented GPU instance so you can apply instruction-driven edits to reference images.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## 1. Directory layout

Place the FLUX Kontext diffusion checkpoint, text encoders, and VAE in ComfyUI's standard model folders:

```text
ComfyUI/
  models/
    diffusion_models/
      flux1-kontext-dev-fp8.safetensors
    text_encoders/
      clip_l.safetensors
      t5xxl_fp8_e4m3fn.safetensors
    vae/
      ae.safetensors
```

## 2. Launch ComfyUI

```bash
python3 main.py --listen 0.0.0.0 --port 8188 --normalvram
```

On 16 GB VRAM GPUs, use `--lowvram` if editing images above `1024x1024`.

## 3. Core editing node chain

1. `Load Image` -> `FluxKontextImageScale` (snaps the input to a Kontext-friendly resolution) -> `VAE Encode`
2. `ReferenceLatent` (attaches the encoded input image latent to the positive conditioning)
3. `DualCLIPLoader` (`clip_l` + `t5xxl_fp8_e4m3fn`, type `flux`) -> `CLIP Text Encode` (describe only what to change and what to preserve, e.g. `"Change the jacket color to navy blue while keeping the lighting and background unchanged"`)
4. `FluxGuidance` (`guidance: 2.5`) -> `KSampler` (`20` steps, `cfg: 1.0`, `euler`, `simple`) -> `VAE Decode` -> `Save Image`

## 4. Consistency tip

For multi-turn edits, always feed the cleanest previous output back into `Load Image` and explicitly state which elements must stay fixed (subject identity, camera angle, lighting) so details do not drift across iterations.

## Cleanup

Download your edited images from `ComfyUI/output/`, then destroy the instance so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
