# Running HunyuanVideo (Diffusers) on a Rented Cloud GPU

Generate high-resolution video clips programmatically with **HunyuanVideo** via **Hugging Face Diffusers** (`HunyuanVideoPipeline`) on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

## 1. Pick a GPU

HunyuanVideo is a 13B-parameter video DiT model. Using NF4/FP8 quantization or CPU offload lets it run on a single 24–48 GB GPU:

| Precision & Offload | Resolution & Frames | Approx. VRAM | Suggested GPU VRAM |
| :--- | :--- | :--- | :--- |
| BF16 + CPU offload + VAE tiling | 544×960, 61 frames | ~20–24 GB | 24–48 GB |
| BF16 (full GPU) + VAE tiling | 720×1280, 129 frames | ~45–60 GB | 80 GB |

Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Install Diffusers & Video Dependencies

SSH into your CloudGPU instance and create an isolated environment:

```bash
python3 -m venv ~/hunyuan-env
source ~/hunyuan-env/bin/activate
pip install --upgrade pip
pip install "diffusers>=0.32.0" transformers accelerate sentencepiece imageio imageio-ffmpeg torch
```

Verify CUDA visibility:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Generate a Video Clip in Python

Save the following as `generate_hunyuan.py`:

```python
import torch
from diffusers import HunyuanVideoPipeline, HunyuanVideoTransformer3DModel
from diffusers.utils import export_to_video

model_id = "hunyuanvideo-community/HunyuanVideo"
transformer = HunyuanVideoTransformer3DModel.from_pretrained(
    model_id,
    subfolder="transformer",
    torch_dtype=torch.bfloat16,
)
pipe = HunyuanVideoPipeline.from_pretrained(
    model_id,
    transformer=transformer,
    torch_dtype=torch.float16,
)
pipe.vae.enable_tiling()
pipe.enable_model_cpu_offload()

frames = pipe(
    prompt="A slow aerial pan over terraced rice fields at sunrise with low mist drifting across the valley",
    height=544,
    width=960,
    num_frames=61,
    num_inference_steps=30,
).frames[0]

export_to_video(frames, "hunyuan_output.mp4", fps=15)
print("Saved hunyuan_output.mp4")
```

Run it:

```bash
python3 generate_hunyuan.py
```

## 4. Clean Up When Done

Copy your rendered `.mp4` clips back (`scp root@<instance-ip>:~/hunyuan_output.mp4 ./`) and destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
