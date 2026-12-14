# ComfyUI Headless API Batch Runner on a Rented GPU

We're the CloudGPU team. This guide shows how to run ComfyUI headless on a rented GPU instance and submit batch jobs programmatically via its `/prompt` and `/history` HTTP endpoints without keeping a browser open.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## 1. Export your workflow in API format

In the ComfyUI UI, enable **Dev mode Options** in Settings, then click **Save (API Format)** to export `workflow_api.json`.

## 2. Start ComfyUI headless on the rented GPU

```bash
python3 main.py --listen 0.0.0.0 --port 8188 --disable-auto-launch
```

If you are working with tight VRAM or mixed-precision checkpoints, pass `--normalvram` (or `--lowvram`) and confirm `GET http://127.0.0.1:8188/system_stats` returns `200 OK`.

## 3. Submit a batch of prompts via Python

```python
import copy
import json
import time
import urllib.request

BASE = "http://127.0.0.1:8188"
with open("workflow_api.json", "r", encoding="utf-8") as f:
    template = json.load(f)

prompts = [
    "minimalist studio product photo of a matte black mechanical keyboard, soft rim lighting",
    "isometric architectural cutaway of a compact server rack, clean technical lighting",
]

for idx, text in enumerate(prompts):
    wf = copy.deepcopy(template)
    # Replace node ID "6" and "3" with your positive prompt and KSampler node IDs
    wf["6"]["inputs"]["text"] = text
    wf["3"]["inputs"]["seed"] = 1000 + idx

    req = urllib.request.Request(
        f"{BASE}/prompt",
        data=json.dumps({"prompt": wf}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        prompt_id = json.loads(r.read().decode())["prompt_id"]
    print(f"Queued {idx}: {prompt_id}")

    while True:
        with urllib.request.urlopen(f"{BASE}/history/{prompt_id}", timeout=30) as r:
            hist = json.loads(r.read().decode())
        if prompt_id in hist:
            print(f"Done {idx}: {list(hist[prompt_id]['outputs'].keys())}")
            break
        time.sleep(2)
```

## 4. Download outputs before destroying the instance

Copy generated files from `ComfyUI/output/` (or fetch via `GET /view?filename=<name>&type=output`) to your local machine or external storage before terminating the instance.

## Cleanup

Destroy the instance when finished so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
