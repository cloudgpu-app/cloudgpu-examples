# Running Real-ESRGAN (Upscaling) on a Rented NVIDIA GPU

> *Disclosure: We're the CloudGPU team. This guide works on any CUDA-capable Linux GPU machine (including a rented GPU on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)).*

This guide walks through running **Real-ESRGAN** (`RealESRGAN_x4plus`, `RealESRGAN_x4plus_anime_6B`) for batch 2×/4× image and video-frame super-resolution on a rented NVIDIA GPU over SSH.

---

## 1. Quick VRAM Sizing

Real-ESRGAN uses tiled inference (`--tile`) so VRAM stays low even when upscaling 2K/4K source images:

| Model / Tile Setting | Precision | Typical VRAM | Recommended GPU Tier |
| :--- | :--- | :--- | :--- |
| `RealESRGAN_x4plus` (`--tile 512`) | `fp16` | ~2–4 GB | Any 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |
| `RealESRGAN_x4plus` (no tiling, 1080p input) | `fp16` | ~6–10 GB | 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |

> Check current GPU availability and per-minute rates on the [CloudGPU pricing page](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed).

---

## 2. Environment Setup

SSH into your GPU instance and create an isolated Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install realesrgan basicsr facexlib gfpgan opencv-python-headless
```

Verify CUDA is visible:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. Batch Upscale Images (`run_realesrgan.py`)

Save the following script as `run_realesrgan.py`:

```python
from pathlib import Path
import cv2
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer

model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
upsampler = RealESRGANer(
    scale=4,
    model_path="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    model=model,
    tile=512,
    tile_pad=10,
    pre_pad=0,
    half=True,
    gpu_id=0,
)

input_dir = Path("inputs")
output_dir = Path("upscaled")
output_dir.mkdir(exist_ok=True)

for img_path in sorted(input_dir.glob("*.png")):
    img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    output, _ = upsampler.enhance(img, outscale=4)
    cv2.imwrite(str(output_dir / f"{img_path.stem}_4x.png"), output)

print(f"Saved 4x upscaled images to {output_dir}/")
```

Run it:

```bash
mkdir -p inputs
# copy your .png files into inputs/
python3 run_realesrgan.py
```

---

## 4. Practical Tips for Rented GPUs

- **Video upscaling**: Extract frames with `ffmpeg -i input.mp4 inputs/frame_%05d.png`, run `run_realesrgan.py`, and re-encode with `ffmpeg -framerate 30 -i upscaled/frame_%05d_4x.png -c:v libx264 -pix_fmt yuv420p out_4x.mp4`.
- **Stop billing when done**: Download your upscaled outputs via `scp` and destroy the instance when finished so per-minute billing stops immediately.

---

## Links

- Deploy a GPU instance: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)
- Current GPU tiers & pricing: [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)
