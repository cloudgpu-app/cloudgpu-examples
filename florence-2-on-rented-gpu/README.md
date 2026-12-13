# Running Florence-2 (Transformers) on a Rented NVIDIA GPU

> *Disclosure: We're the CloudGPU team. This guide works on any CUDA-capable Linux GPU machine (including a rented GPU on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)).*

This guide walks through running **Florence-2** (`Florence-2-base-ft` / `Florence-2-large-ft`) for OCR, region OCR, object detection, and detailed image captioning on a rented NVIDIA GPU over SSH.

---

## 1. Quick VRAM Sizing

Florence-2 models are compact (<1B parameters), making them well-suited for high-throughput batch OCR and vision pipelines on single rented GPUs:

| Model | Precision | Typical VRAM (Batch 1–8) | Recommended GPU Tier |
| :--- | :--- | :--- | :--- |
| `Florence-2-base-ft` (0.23B) | `fp16` / `bf16` | ~1.5–4 GB | Any 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |
| `Florence-2-large-ft` (0.77B) | `fp16` / `bf16` | ~3–8 GB | Any 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |

> Check current GPU availability and per-minute rates on the [CloudGPU pricing page](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed).

---

## 2. Environment Setup

SSH into your GPU instance and create a clean Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install "transformers>=4.45.0" einops timm pillow requests
```

Verify CUDA is visible:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. Run OCR, Detection, and Captioning (`run_florence2.py`)

Save the following script as `run_florence2.py`:

```python
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

device = "cuda" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

model_id = "microsoft/Florence-2-large-ft"
model = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype=torch_dtype, trust_remote_code=True
).to(device)
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

image = Image.open("sample.jpg").convert("RGB")

def run_task(task_prompt: str):
    inputs = processor(text=task_prompt, images=image, return_tensors="pt").to(device, torch_dtype)
    with torch.inference_mode():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            num_beams=3,
        )
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    return processor.post_process_generation(
        generated_text, task=task_prompt, image_size=(image.width, image.height)
    )

print("Detailed Caption:", run_task("<MORE_DETAILED_CAPTION>"))
print("OCR:", run_task("<OCR>"))
print("Object Detection:", run_task("<OD>"))
```

Run it:

```bash
python3 run_florence2.py
```

---

## 4. Practical Tips for Rented GPUs

- **High-throughput batch jobs**: Because `Florence-2-large-ft` uses only ~3–8 GB of VRAM, you can run multiple worker processes or larger batches on a single 24 GB GPU to process thousands of images quickly.
- **Save outputs before destroying the instance**: Write structured JSONL outputs locally, copy them back via `scp`, and destroy the instance when finished so per-minute billing stops immediately.

---

## Links

- Deploy a GPU instance: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)
- Current GPU tiers & pricing: [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)
