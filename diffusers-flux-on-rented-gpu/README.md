# Running Hugging Face Diffusers (FLUX.1 & SDXL) on a Rented Cloud GPU

Generate images programmatically with **Hugging Face Diffusers** (`FluxPipeline` / `StableDiffusionXLPipeline`) on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

## 1. Pick a GPU by Pipeline & Precision

| Pipeline | Precision / Offload | Approx. VRAM | Suggested GPU VRAM |
| :--- | :--- | :--- | :--- |
| SDXL 1.0 | FP16 | ~8–10 GB | 16–24 GB |
| FLUX.1 Schnell / Dev | BF16 + `enable_model_cpu_offload()` | ~16–20 GB | 24 GB |
| FLUX.1 Schnell / Dev (full GPU) | BF16 (no offload) | ~26–32 GB | 48 GB |

Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Install Diffusers

SSH into your CloudGPU instance and create an isolated environment:

```bash
python3 -m venv ~/diffusers-env
source ~/diffusers-env/bin/activate
pip install --upgrade pip
pip install diffusers transformers accelerate sentencepiece protobuf torch
```

Verify CUDA visibility:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Generate Images with FLUX.1 Schnell

Save the following as `generate_flux.py`:

```python
import torch
from diffusers import FluxPipeline

pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-schnell",
    torch_dtype=torch.bfloat16,
)
# Use pipe.to("cuda") on 48 GB+ GPUs; use CPU offload on 24 GB GPUs:
pipe.enable_model_cpu_offload()

image = pipe(
    "An isometric architectural cutaway of a modern GPU data center rack, clean studio lighting",
    guidance_scale=0.0,
    num_inference_steps=4,
    max_sequence_length=256,
    generator=torch.Generator("cpu").manual_seed(42),
).images[0]

image.save("flux_output.png")
print("Saved flux_output.png")
```

Run it:

```bash
python3 generate_flux.py
```

## 4. Clean Up When Done

Copy your generated images back (`scp root@<instance-ip>:~/flux_output.png .`) and destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
