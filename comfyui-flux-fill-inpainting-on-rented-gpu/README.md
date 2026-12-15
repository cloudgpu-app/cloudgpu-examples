# ComfyUI FLUX.1-Fill Inpainting on a Rented Cloud GPU

Run FLUX.1-Fill inpainting and outpainting in ComfyUI on a single rented GPU, using FP8 weights when targeting 24 GB cards and driving batch jobs through ComfyUI's `/prompt` API.

*We're the CloudGPU team. This guide works on any Linux GPU host running ComfyUI with CUDA and Python 3.10+.*

---

## 1. Size Your GPU Before Renting

FLUX.1-Fill runs a 12B diffusion transformer alongside CLIP-L, T5-XXL, and a 16-channel VAE:

- **24 GB VRAM:** Use FP8 diffusion weights (`flux1-fill-dev-fp8`) + FP8 T5-XXL (`t5xxl_fp8_e4m3fn`) and launch ComfyUI with `--normalvram`.
- **48 GB+ VRAM:** Run full BF16 weights with `--highvram` to keep text encoders and VAE resident between batch jobs.

On [CloudGPU](https://cloudgpu.app), instances use per-minute billing (1-minute minimum, stops when destroyed — see [cloudgpu.app/pricing](https://cloudgpu.app/pricing) for current rates and availability).

---

## 2. Place Model Weights

```bash
mkdir -p ComfyUI/models/diffusion_models ComfyUI/models/text_encoders ComfyUI/models/vae
# Place the downloaded files in:
#   ComfyUI/models/diffusion_models/flux1-fill-dev-fp8.safetensors
#   ComfyUI/models/text_encoders/clip_l.safetensors
#   ComfyUI/models/text_encoders/t5xxl_fp8_e4m3fn.safetensors
#   ComfyUI/models/vae/ae.safetensors
```

Start ComfyUI headlessly:

```bash
cd ComfyUI
python3 main.py --listen 0.0.0.0 --port 8188 --normalvram
```

---

## 3. Queue an Inpainting Job via the ComfyUI API

Place your source image (`input.png`) and binary mask (`mask.png`, white = region to regenerate) into `ComfyUI/input/`, export your `FLUX.1-Fill` workflow using **Save (API Format)** as `flux_fill_api.json`, and submit it with Python:

```python
import json
import urllib.request
from pathlib import Path

API = "http://127.0.0.1:8188"
workflow = json.loads(Path("flux_fill_api.json").read_text(encoding="utf-8"))

# Update prompt text and seed on your workflow's node IDs
workflow["6"]["inputs"]["text"] = "brushed aluminum desk lamp on a warm oak desk, soft studio light"
workflow["25"]["inputs"]["noise_seed"] = 42

req = urllib.request.Request(
    f"{API}/prompt",
    data=json.dumps({"prompt": workflow}).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req) as resp:
    print(json.loads(resp.read().decode()))
```

---

## 4. Practical Tips

- **Feather masks slightly:** A 4–8 px Gaussian blur on the mask edge helps FLUX.1-Fill blend lighting cleanly into the untouched background.
- **Avoid OOM at high resolution:** Use **Tiled VAE Decode** if inpainting images larger than `1536×1536` on a 24 GB GPU.
- **Clean teardown:** Download generated images from `ComfyUI/output/` and destroy the GPU instance when finished so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [cloudgpu.app/pricing](https://cloudgpu.app/pricing)).
