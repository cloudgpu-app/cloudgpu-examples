# Running Wan 2.2 Video Generation (Diffusers) on a Rented Cloud GPU

Generate short videos programmatically with **Wan 2.2** via **Hugging Face Diffusers** (`WanPipeline`) on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

> Prefer a visual node-graph workflow? See [`../comfyui-on-rented-gpu/`](../comfyui-on-rented-gpu/).

## 1. Pick a GPU by Wan 2.2 Variant

| Variant | Precision / Offload | Approx. VRAM | Suggested GPU VRAM |
| :--- | :--- | :--- | :--- |
| `Wan-AI/Wan2.2-TI2V-5B-Diffusers` | BF16 + CPU offload | ~16–20 GB | 24 GB |
| `Wan-AI/Wan2.2-TI2V-5B-Diffusers` (full GPU) | BF16 | ~24–28 GB | 48 GB |
| `Wan-AI/Wan2.2-T2V-A14B-Diffusers` | BF16 + CPU offload | ~32–42 GB | 48–80 GB |

Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Install Diffusers & Video Dependencies

SSH into your CloudGPU instance and create an isolated environment:

```bash
python3 -m venv ~/wan-env
source ~/wan-env/bin/activate
pip install --upgrade pip
pip install "diffusers>=0.34.0" transformers accelerate ftfy imageio imageio-ffmpeg torch
```

Verify CUDA visibility:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Generate a Video Clip in Python

Save the following as `generate_wan.py`:

```python
import torch
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.utils import export_to_video

model_id = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
pipe = WanPipeline.from_pretrained(model_id, vae=vae, torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()

frames = pipe(
    prompt="A slow cinematic dolly shot across a sunlit rooftop garden after rain, soft reflections, 35mm film look",
    negative_prompt="blurry, low quality, distorted, watermark",
    height=704,
    width=1280,
    num_frames=81,
    guidance_scale=5.0,
    num_inference_steps=30,
).frames[0]

export_to_video(frames, "wan22_output.mp4", fps=24)
print("Saved wan22_output.mp4")
```

Run it:

```bash
python3 generate_wan.py
```

## 4. Clean Up When Done

Copy your rendered `.mp4` clips back (`scp root@<instance-ip>:~/wan22_output.mp4 ./`) and destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
