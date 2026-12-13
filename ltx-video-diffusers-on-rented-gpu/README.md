# Running LTX-Video (Diffusers) on a Rented Cloud GPU

Generate video clips programmatically with **LTX-Video** via **Hugging Face Diffusers** (`LTXPipeline`) on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

## 1. Pick a GPU

LTX-Video is a compact DiT video model that fits comfortably on a single 16–24 GB GPU:

| Resolution & Frames | Precision | Approx. VRAM | Suggested GPU VRAM |
| :--- | :--- | :--- | :--- |
| 704×480, 81–121 frames | BF16 + CPU offload | ~12–16 GB | 16–24 GB |
| 768×512, 161 frames (full GPU) | BF16 | ~20–24 GB | 24–48 GB |

Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Install Diffusers & Video Dependencies

SSH into your CloudGPU instance and create an isolated environment:

```bash
python3 -m venv ~/ltx-env
source ~/ltx-env/bin/activate
pip install --upgrade pip
pip install "diffusers>=0.32.0" transformers accelerate sentencepiece imageio imageio-ffmpeg torch
```

Verify CUDA visibility:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Generate a Video Clip in Python

Save the following as `generate_ltx.py`:

```python
import torch
from diffusers import LTXPipeline
from diffusers.utils import export_to_video

pipe = LTXPipeline.from_pretrained(
    "Lightricks/LTX-Video",
    torch_dtype=torch.bfloat16,
)
pipe.enable_model_cpu_offload()

frames = pipe(
    prompt="A steady tracking shot of ocean waves breaking over basalt rocks at golden hour, crisp foam detail",
    negative_prompt="worst quality, inconsistent motion, blurry, jittery, distorted",
    width=704,
    height=480,
    num_frames=121,
    num_inference_steps=40,
).frames[0]

export_to_video(frames, "ltx_output.mp4", fps=24)
print("Saved ltx_output.mp4")
```

Run it:

```bash
python3 generate_ltx.py
```

## 4. Clean Up When Done

Copy your rendered `.mp4` clips back (`scp root@<instance-ip>:~/ltx_output.mp4 ./`) and destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
