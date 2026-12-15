# ComfyUI FLUX.1-Redux Style Transfer & Image Variation on a Rented Cloud GPU

Run FLUX.1-Redux image variations and style-guided generation in ComfyUI on a rented GPU, combining SigLIP vision encoding with FLUX.1-dev/schnell diffusion and queuing batch jobs via ComfyUI's `/prompt` API.

*We're the CloudGPU team. This guide works on any Linux GPU host running ComfyUI with CUDA and Python 3.10+.*

---

## 1. Size Your GPU Before Renting

FLUX.1-Redux adds a SigLIP vision encoder (`sigclip_vision_patch14_384`) and style adapter (`flux1-redux-dev.safetensors`) alongside the base FLUX diffusion model:

- **24 GB VRAM:** Use FP8 FLUX weights + FP8 T5-XXL and start ComfyUI with `--normalvram`.
- **48 GB+ VRAM:** Run BF16 weights with `--highvram` to keep vision and text encoders resident across batches.

On [CloudGPU](https://cloudgpu.app), instances use per-minute billing (1-minute minimum, stops when destroyed — see [cloudgpu.app/pricing](https://cloudgpu.app/pricing) for current rates and availability).

---

## 2. Place Model Weights

```bash
mkdir -p ComfyUI/models/style_models ComfyUI/models/clip_vision
# Place downloaded weights in:
#   ComfyUI/models/style_models/flux1-redux-dev.safetensors
#   ComfyUI/models/clip_vision/sigclip_vision_patch14_384.safetensors
# Plus your base FLUX diffusion model, CLIP-L, T5-XXL, and ae.safetensors VAE.
```

Launch ComfyUI headlessly:

```bash
cd ComfyUI
python3 main.py --listen 0.0.0.0 --port 8188 --normalvram
```

---

## 3. Queue Batch Style Variations via Python

Place reference images in `ComfyUI/input/`, export your Redux workflow via **Save (API Format)** as `flux_redux_api.json`, and run a batch sweep over seeds or reference images:

```python
import json
import urllib.request
from pathlib import Path

API = "http://127.0.0.1:8188"
base_workflow = json.loads(Path("flux_redux_api.json").read_text(encoding="utf-8"))

for seed in (101, 202, 303):
    wf = json.loads(json.dumps(base_workflow))
    wf["40"]["inputs"]["image"] = "reference_style.png"  # LoadImage node ID
    wf["25"]["inputs"]["noise_seed"] = seed              # RandomNoise node ID

    req = urllib.request.Request(
        f"{API}/prompt",
        data=json.dumps({"prompt": wf}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        print(f"seed={seed} ->", json.loads(resp.read().decode()))
```

---

## 4. Practical Tips

- **Control style strength:** Use the `ApplyStyleModel` node's `strength` and `strength_type` (`multiply` vs `attn_bias`) to balance reference style against your text prompt.
- **Avoid duplicate encoder reloads:** Keep the same base FLUX checkpoint across the entire batch so ComfyUI reuses cached model weights.
- **Clean teardown:** Download generated images from `ComfyUI/output/` and destroy the GPU instance when finished so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [cloudgpu.app/pricing](https://cloudgpu.app/pricing)).
