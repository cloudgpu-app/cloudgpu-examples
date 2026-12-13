# Running SAM 2 (Segment Anything 2) on a Rented Cloud GPU

Run image and video object segmentation with **SAM 2** (`sam2`) on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

## 1. Pick a GPU by Checkpoint & Video Length

| Checkpoint | Params | Approx. VRAM (Image / Video) | Suggested GPU VRAM |
| :--- | :--- | :--- | :--- |
| `sam2.1-hiera-small` | 46M | ~2–4 GB | 8 GB+ |
| `sam2.1-hiera-base-plus` | 81M | ~4–6 GB | 8–16 GB+ |
| `sam2.1-hiera-large` | 224M | ~6–12 GB | 16–24 GB |

Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Install SAM 2

SSH into your CloudGPU instance and create an isolated environment:

```bash
python3 -m venv ~/sam2-env
source ~/sam2-env/bin/activate
pip install --upgrade pip
pip install "git+https://github.com/facebookresearch/sam2.git" pillow numpy
```

Verify CUDA visibility:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Run Image Segmentation in Python

Save the following as `segment_image.py`:

```python
import numpy as np
import torch
from PIL import Image
from sam2.sam2_image_predictor import SAM2ImagePredictor

predictor = SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-large")

image = np.array(Image.open("sample.jpg").convert("RGB"))
point_coords = np.array([[500, 375]])
point_labels = np.array([1])  # 1 = foreground, 0 = background

with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    predictor.set_image(image)
    masks, scores, _ = predictor.predict(
        point_coords=point_coords,
        point_labels=point_labels,
        multimask_output=True,
    )

best_idx = int(np.argmax(scores))
Image.fromarray((masks[best_idx] * 255).astype(np.uint8)).save("mask.png")
print(f"Saved mask.png (score={scores[best_idx]:.3f})")
```

Run it:

```bash
python3 segment_image.py
```

## 4. Clean Up When Done

Copy your masks back (`scp root@<instance-ip>:~/mask.png .`) and destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
