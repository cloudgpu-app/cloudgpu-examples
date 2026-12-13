# Running Stable Diffusion 3.5 (Diffusers) on a Rented NVIDIA GPU

> *Disclosure: We're the CloudGPU team. This guide works on any CUDA-capable Linux GPU machine (including a rented GPU on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)).*

This guide walks through running **Stable Diffusion 3.5 Large** and **Stable Diffusion 3.5 Large Turbo** (`stabilityai/stable-diffusion-3.5-large`, `stabilityai/stable-diffusion-3.5-large-turbo`) using Hugging Face `diffusers` on a rented NVIDIA GPU over SSH.

---

## 1. Quick VRAM Sizing

SD3.5 Large (8.1B parameters + T5-XXL text encoder) benefits from either a 48–80 GB GPU at full `bf16` or CPU offloading / 4-bit quantization on 24 GB GPUs:

| Model / Strategy | Precision | Typical VRAM | Recommended GPU Tier |
| :--- | :--- | :--- | :--- |
| `stable-diffusion-3.5-large` (full GPU) | `bf16` | ~28–34 GB | 48 GB–80 GB (e.g., A6000 / L40S / A100) |
| `stable-diffusion-3.5-large` + `enable_model_cpu_offload()` | `bf16` | ~18–22 GB | 24 GB+ (e.g., RTX 4090 / A10G) |
| `stable-diffusion-3.5-large-turbo` (4 steps) | `bf16` + offload | ~18–22 GB | 24 GB+ (e.g., RTX 4090 / A10G) |

> Check current GPU availability and per-minute rates on the [CloudGPU pricing page](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed).

---

## 2. Environment Setup

SSH into your GPU instance and create a clean Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install "diffusers>=0.32.0" transformers accelerate sentencepiece protobuf pillow
```

Log in to Hugging Face (required for gated Stability AI repositories):

```bash
huggingface-cli login
```

---

## 3. Generate Images (`run_sd35.py`)

Save the following script as `run_sd35.py`:

```python
import torch
from diffusers import StableDiffusion3Pipeline

model_id = "stabilityai/stable-diffusion-3.5-large-turbo"
pipe = StableDiffusion3Pipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16)

# Use model CPU offload on 24 GB GPUs; on 48–80 GB GPUs use pipe.to("cuda")
pipe.enable_model_cpu_offload()

prompt = (
    "Architectural photography of a minimalist concrete and glass library nestled "
    "in a misty pine forest at golden hour, warm interior lighting, crisp reflections, "
    "shot on medium format camera."
)

image = pipe(
    prompt=prompt,
    num_inference_steps=4,      # Use 28–40 steps for non-turbo sd3.5-large
    guidance_scale=0.0,         # Use 4.5–7.0 for non-turbo sd3.5-large
    height=1024,
    width=1024,
    generator=torch.Generator(device="cuda").manual_seed(42),
).images[0]

image.save("sd35_output.png")
print("Saved sd35_output.png")
```

Run it:

```bash
python3 run_sd35.py
```

---

## 4. Practical Tips for Rented GPUs

- **48–80 GB GPUs**: Replace `pipe.enable_model_cpu_offload()` with `pipe.to("cuda")` to keep the T5-XXL encoder and MMDiT resident in VRAM across batch prompts.
- **Download outputs before destroying the instance**: Copy generated `.png` files back with `scp` and destroy the instance when finished so per-minute billing stops immediately.

---

## Links

- Deploy a GPU instance: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)
- Current GPU tiers & pricing: [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)
