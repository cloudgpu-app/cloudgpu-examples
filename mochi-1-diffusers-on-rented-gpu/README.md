# Running Mochi 1 Preview (Diffusers) on a Rented NVIDIA GPU

> *Disclosure: We're the CloudGPU team. This guide works on any CUDA-capable Linux GPU machine (including a rented GPU on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)).*

This guide walks through running **Mochi 1 Preview** (`genmo/mochi-1-preview`) text-to-video generation using Hugging Face `diffusers` on a rented NVIDIA GPU over SSH.

---

## 1. Quick VRAM Sizing

Mochi 1 Preview is a 10B-parameter Asymmetric Diffusion Transformer (AsymmDiT) video model generating 480p clips at 30 fps. Memory usage depends on precision and whether CPU offloading and VAE tiling are enabled:

| Configuration | Precision / Memory Strategy | Typical VRAM | Recommended GPU Tier |
| :--- | :--- | :--- | :--- |
| Full GPU (`pipe.to("cuda")`, 84 frames) | `bf16` | ~42–48 GB | 48 GB–80 GB (e.g., A6000 / A100 / H100) |
| Model CPU offload + VAE tiling (84 frames) | `bf16` + `enable_model_cpu_offload()` | ~22–28 GB | 24 GB–48 GB (e.g., RTX 4090 / L40S / A6000) |
| Sequential CPU offload + VAE tiling (84 frames) | `bf16` + `enable_sequential_cpu_offload()` | ~14–18 GB | 24 GB+ (e.g., RTX 4090 / A10G) |

> Check current GPU availability and per-minute rates on the [CloudGPU pricing page](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed).

---

## 2. Environment Setup

SSH into your GPU instance and set up a clean Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install "diffusers>=0.32.0" transformers accelerate sentencepiece imageio imageio-ffmpeg
```

Verify CUDA is available:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. Generate Video (`run_mochi1.py`)

Save the following script as `run_mochi1.py`:

```python
import torch
from diffusers import MochiPipeline
from diffusers.utils import export_to_video

model_id = "genmo/mochi-1-preview"
pipe = MochiPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16)

# Use model CPU offload + VAE tiling on 24–48 GB GPUs;
# on 80 GB GPUs (A100/H100), you can use pipe.to("cuda") directly.
pipe.enable_model_cpu_offload()
pipe.enable_vae_tiling()

prompt = (
    "Close-up handheld shot of a barista pouring steamed milk into a ceramic cup "
    "of espresso, forming a crisp rosetta pattern, warm morning sunlight streaming "
    "through a cafe window, natural motion."
)

with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
    frames = pipe(
        prompt=prompt,
        num_frames=84,
        num_inference_steps=64,
        guidance_scale=4.5,
        generator=torch.Generator(device="cuda").manual_seed(42),
    ).frames[0]

export_to_video(frames, "mochi1_output.mp4", fps=30)
print("Saved mochi1_output.mp4")
```

Run it:

```bash
python3 run_mochi1.py
```

---

## 4. Practical Tips for Rented GPUs

- **VAE tiling**: Keep `pipe.enable_vae_tiling()` enabled whenever generating 84-frame clips to prevent OOM spikes during video decoding.
- **24 GB GPUs**: If `enable_model_cpu_offload()` still hits OOM, switch to `pipe.enable_sequential_cpu_offload()` or reduce `num_frames` (e.g., `49` frames).
- **Save outputs before destroying the instance**: Download your `.mp4` files with `scp` and destroy the instance when done so per-minute billing stops immediately.

---

## Links

- Deploy a GPU instance: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)
- Current GPU tiers & pricing: [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)
