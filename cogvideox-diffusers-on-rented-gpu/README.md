# Running CogVideoX (Diffusers) on a Rented NVIDIA GPU

> *Disclosure: We're the CloudGPU team. This guide works on any CUDA-capable Linux GPU machine (including a rented GPU on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)).*

This guide walks through running **CogVideoX-5B** and **CogVideoX1.5-5B** text-to-video (T2V) and image-to-video (I2V) generation using Hugging Face `diffusers` on a rented NVIDIA GPU over SSH.

---

## 1. Quick VRAM Sizing

CogVideoX uses a 3D causal VAE and a DiT transformer backbone. Memory usage scales with resolution, frame count, and whether CPU offloading or quantization is enabled:

| Model / Mode | Precision / Memory Strategy | Typical VRAM | Recommended GPU Tier |
| :--- | :--- | :--- | :--- |
| `THUDM/CogVideoX-2b` (720×480, 49 frames) | `fp16` + VAE tiling | ~12–16 GB | 24 GB+ (e.g., RTX 4090 / A10 / L4) |
| `THUDM/CogVideoX-5b` (720×480, 49 frames) | `bf16` + `enable_model_cpu_offload()` + VAE tiling | ~16–20 GB | 24 GB+ (e.g., RTX 4090 / A10G) |
| `THUDM/CogVideoX-5b` (full GPU, no offload) | `bf16` | ~26–32 GB | 48 GB–80 GB (e.g., A6000 / A100 / H100) |
| `THUDM/CogVideoX1.5-5B` / `CogVideoX1.5-5B-I2V` (768×1360, 81 frames) | `bf16` + VAE slicing & tiling | ~32–48 GB | 48 GB–80 GB (e.g., A100 / H100) |

> Check current GPU availability and per-minute rates on the [CloudGPU pricing page](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed).

---

## 2. Environment Setup

SSH into your GPU instance and create an isolated Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install "diffusers>=0.32.0" transformers accelerate sentencepiece imageio imageio-ffmpeg
```

Verify CUDA is visible:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. Text-to-Video (`CogVideoX-5b`)

Save the following as `run_cogvideox_t2v.py`:

```python
import torch
from diffusers import CogVideoXPipeline
from diffusers.utils import export_to_video

model_id = "THUDM/CogVideoX-5b"
pipe = CogVideoXPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16)

# Enable these for 24 GB GPUs; on 80 GB GPUs you can use pipe.to("cuda") instead
pipe.enable_model_cpu_offload()
pipe.vae.enable_slicing()
pipe.vae.enable_tiling()

prompt = (
    "A cinematic tracking shot of a red tram gliding through a rain-slicked "
    "cobblestone street at dusk, warm streetlights reflecting on wet stone, "
    "shallow depth of field, 35mm film grain."
)

video_frames = pipe(
    prompt=prompt,
    num_videos_per_prompt=1,
    num_inference_steps=50,
    num_frames=49,
    guidance_scale=6.0,
    generator=torch.Generator(device="cuda").manual_seed(42),
).frames[0]

export_to_video(video_frames, "cogvideox_t2v.mp4", fps=8)
print("Saved cogvideox_t2v.mp4")
```

Run it:

```bash
python3 run_cogvideox_t2v.py
```

---

## 4. Image-to-Video (`CogVideoX1.5-5B-I2V`)

Save the following as `run_cogvideox_i2v.py`:

```python
import torch
from diffusers import CogVideoXImageToVideoPipeline
from diffusers.utils import export_to_video, load_image

model_id = "THUDM/CogVideoX1.5-5B-I2V"
pipe = CogVideoXImageToVideoPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16)

pipe.enable_model_cpu_offload()
pipe.vae.enable_slicing()
pipe.vae.enable_tiling()

image = load_image("input.png")
prompt = "Slow camera push-in as gentle wind moves the leaves and clouds drift across the sky."

video_frames = pipe(
    prompt=prompt,
    image=image,
    num_videos_per_prompt=1,
    num_inference_steps=50,
    num_frames=81,
    guidance_scale=6.0,
    generator=torch.Generator(device="cuda").manual_seed(42),
).frames[0]

export_to_video(video_frames, "cogvideox_i2v.mp4", fps=16)
print("Saved cogvideox_i2v.mp4")
```

---

## 5. Practical Tips for Rented GPUs

- **24 GB GPUs (RTX 4090 / A10G)**: Always keep `pipe.enable_model_cpu_offload()`, `pipe.vae.enable_slicing()`, and `pipe.vae.enable_tiling()` enabled to avoid OOM during the 3D VAE decode step.
- **80 GB GPUs (A100 / H100)**: Replace `enable_model_cpu_offload()` with `pipe.to("cuda")` for faster batch generation across multiple prompts.
- **Download outputs before destroying the instance**: Copy `.mp4` files back with `scp` and destroy the instance when finished so per-minute billing stops immediately.

---

## Links

- Deploy a GPU instance: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)
- Current GPU tiers & pricing: [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)
