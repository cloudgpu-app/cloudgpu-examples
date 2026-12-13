# Running Depth Anything V2 (Transformers) on a Rented NVIDIA GPU

> *Disclosure: We're the CloudGPU team. This guide works on any CUDA-capable Linux GPU machine (including a rented GPU on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)).*

This guide walks through running **Depth Anything V2** (`depth-anything/Depth-Anything-V2-Large-hf`) for fast batch monocular depth-map generation (useful for ControlNet, 3D reconstruction, and VFX pipelines) on a rented NVIDIA GPU over SSH.

---

## 1. Quick VRAM Sizing

Depth Anything V2 models are compact vision transformers that run at high batch throughput on any modern NVIDIA GPU:

| Model | Precision | Typical VRAM | Recommended GPU Tier |
| :--- | :--- | :--- | :--- |
| `Depth-Anything-V2-Small-hf` (24.8M) | `fp16` | ~1–2 GB | Any 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |
| `Depth-Anything-V2-Base-hf` (97.5M) | `fp16` | ~2–3 GB | Any 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |
| `Depth-Anything-V2-Large-hf` (335.3M) | `fp16` | ~3–6 GB | Any 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |

> Check current GPU availability and per-minute rates on the [CloudGPU pricing page](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed).

---

## 2. Environment Setup

SSH into your GPU instance and create a clean Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install "transformers>=4.45.0" pillow numpy
```

Verify CUDA is visible:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. Batch Depth Map Generation (`run_depth_anything_v2.py`)

Save the following script as `run_depth_anything_v2.py`:

```python
from pathlib import Path
import torch
from PIL import Image
from transformers import pipeline

pipe = pipeline(
    task="depth-estimation",
    model="depth-anything/Depth-Anything-V2-Large-hf",
    device=0,
    torch_dtype=torch.float16,
)

input_dir = Path("frames")
output_dir = Path("depth_maps")
output_dir.mkdir(exist_ok=True)

for img_path in sorted(input_dir.glob("*.png")):
    image = Image.open(img_path).convert("RGB")
    result = pipe(image)
    depth_img = result["depth"]
    depth_img.save(output_dir / f"{img_path.stem}_depth.png")

print(f"Saved depth maps to {output_dir}/")
```

Run it:

```bash
mkdir -p frames
# copy your .png frames into frames/
python3 run_depth_anything_v2.py
```

---

## 4. Practical Tips for Rented GPUs

- **Video frame pipelines**: Extract video frames with `ffmpeg -i input.mp4 frames/frame_%05d.png`, run `run_depth_anything_v2.py`, and re-encode depth video with `ffmpeg` on the same GPU instance.
- **Stop billing when done**: Download your `depth_maps/` outputs via `scp` and destroy the instance when finished so per-minute billing stops immediately.

---

## Links

- Deploy a GPU instance: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)
- Current GPU tiers & pricing: [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)
