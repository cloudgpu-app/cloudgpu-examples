# Running Grounding DINO (Transformers) on a Rented NVIDIA GPU

> *Disclosure: We're the CloudGPU team. This guide works on any CUDA-capable Linux GPU machine (including a rented GPU on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)).*

This guide walks through running **Grounding DINO** (`IDEA-Research/grounding-dino-base`) for zero-shot, text-prompted object detection (useful for auto-labeling datasets and pairing with SAM2 for segmentation) on a rented NVIDIA GPU over SSH.

---

## 1. Quick VRAM Sizing

Grounding DINO is lightweight and runs comfortably on any 16–24 GB GPU:

| Model | Precision | Typical VRAM | Recommended GPU Tier |
| :--- | :--- | :--- | :--- |
| `IDEA-Research/grounding-dino-tiny` | `fp16` / `fp32` | ~2–3 GB | Any 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |
| `IDEA-Research/grounding-dino-base` | `fp16` / `fp32` | ~3–5 GB | Any 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |

> Check current GPU availability and per-minute rates on the [CloudGPU pricing page](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed).

---

## 2. Environment Setup

SSH into your GPU instance and create a clean Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install "transformers>=4.45.0" pillow
```

Verify CUDA is visible:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. Run Open-Vocabulary Detection (`run_grounding_dino.py`)

Save the following script as `run_grounding_dino.py`:

```python
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

device = "cuda" if torch.cuda.is_available() else "cpu"
model_id = "IDEA-Research/grounding-dino-base"

processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)

image = Image.open("sample.jpg").convert("RGB")
# Text queries must be lowercase and end with a period
text = "a person. a bicycle. a traffic light."

inputs = processor(images=image, text=text, return_tensors="pt").to(device)
with torch.no_grad():
    outputs = model(**inputs)

results = processor.post_process_grounded_object_detection(
    outputs,
    inputs.input_ids,
    box_threshold=0.35,
    text_threshold=0.25,
    target_sizes=[image.size[::-1]],
)[0]

for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
    coords = [round(v, 1) for v in box.tolist()]
    print(f"{label:16s} score={score:.3f} box={coords}")
```

Run it:

```bash
python3 run_grounding_dino.py
```

---

## 4. Practical Tips for Rented GPUs

- **Auto-labeling pipelines**: Combine Grounding DINO bounding boxes with [SAM2](../sam2-on-rented-gpu/README.md) on the same 24 GB GPU to generate COCO/YOLO segmentation annotations in one pass.
- **Stop billing when done**: Download your annotation JSON files via `scp` and destroy the instance when finished so per-minute billing stops immediately.

---

## Links

- Deploy a GPU instance: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)
- Current GPU tiers & pricing: [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)
