# Running BiRefNet (Background Removal) on a Rented NVIDIA GPU

> *Disclosure: We're the CloudGPU team. This guide works on any CUDA-capable Linux GPU machine (including a rented GPU on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)).*

This guide walks through running **BiRefNet** (`ZhengPeng7/BiRefNet` / `ZhengPeng7/BiRefNet_HR`) for high-resolution background removal and foreground matte extraction on a rented NVIDIA GPU over SSH.

---

## 1. Quick VRAM Sizing

BiRefNet runs cleanly in `fp16` on any 16–24 GB GPU, even for high-resolution 1024×1024 or 2048×2048 batches:

| Model / Resolution | Precision | Typical VRAM | Recommended GPU Tier |
| :--- | :--- | :--- | :--- |
| `ZhengPeng7/BiRefNet` (1024×1024) | `fp16` | ~3–5 GB | Any 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |
| `ZhengPeng7/BiRefNet_HR` (2048×2048) | `fp16` | ~6–10 GB | 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |

> Check current GPU availability and per-minute rates on the [CloudGPU pricing page](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed).

---

## 2. Environment Setup

SSH into your GPU instance and create a clean Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install "transformers>=4.45.0" timm kornia einops pillow
```

Verify CUDA is visible:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. Batch Background Removal (`run_birefnet.py`)

Save the following script as `run_birefnet.py`:

```python
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForImageSegmentation.from_pretrained(
    "ZhengPeng7/BiRefNet", trust_remote_code=True
).to(device).eval().half()

transform = transforms.Compose([
    transforms.Resize((1024, 1024)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

input_dir = Path("inputs")
output_dir = Path("cutouts")
output_dir.mkdir(exist_ok=True)

for img_path in sorted(input_dir.glob("*.jpg")):
    image = Image.open(img_path).convert("RGB")
    inp = transform(image).unsqueeze(0).to(device).half()
    with torch.inference_mode():
        preds = model(inp)[-1].sigmoid().cpu()
    mask = transforms.ToPILImage()(preds[0].squeeze()).resize(image.size)
    out = image.copy()
    out.putalpha(mask)
    out.save(output_dir / f"{img_path.stem}.png")

print(f"Saved transparent PNGs to {output_dir}/")
```

Run it:

```bash
mkdir -p inputs
# copy your .jpg images into inputs/
python3 run_birefnet.py
```

---

## 4. Practical Tips for Rented GPUs

- **High-throughput e-commerce / creative batches**: Keep the model loaded in VRAM and process thousands of product photos in a single run, or spawn multiple workers on a 24 GB GPU.
- **Stop billing when done**: Download your `cutouts/` PNGs via `scp` and destroy the instance when finished so per-minute billing stops immediately.

---

## Links

- Deploy a GPU instance: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)
- Current GPU tiers & pricing: [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)
