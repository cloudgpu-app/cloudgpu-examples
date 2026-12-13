# Running SmolDocling / Granite-Docling (vLLM) on a Rented NVIDIA GPU

> *Disclosure: We're the CloudGPU team. This guide works on any CUDA-capable Linux GPU machine (including a rented GPU on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)).*

This guide walks through serving **SmolDocling-256M** (`ds4sd/SmolDocling-256M-preview`) with **vLLM** for high-throughput PDF/document page parsing (tables, equations, code blocks, and layout to DocTags / Markdown) on a rented NVIDIA GPU over SSH.

---

## 1. Quick VRAM Sizing

SmolDocling-256M is an ultra-compact vision-language model designed specifically for document conversion, allowing high concurrency on a single 16–24 GB GPU:

| Model / Precision | Typical VRAM (weights + KV cache) | Recommended GPU Tier |
| :--- | :--- | :--- |
| `ds4sd/SmolDocling-256M-preview` (`bf16`) | ~2–6 GB | Any 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |

> Check current GPU availability and per-minute rates on the [CloudGPU pricing page](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed).

---

## 2. Environment Setup

SSH into your GPU instance and install vLLM + `docling-core`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "vllm>=0.7.3" docling-core pillow
```

---

## 3. Start the vLLM Server

```bash
vllm serve ds4sd/SmolDocling-256M-preview \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85 \
  --host 0.0.0.0 \
  --port 8000
```

---

## 4. Convert a Document Page to Markdown (`convert_page.py`)

```python
import base64
from openai import OpenAI
from docling_core.types.doc import DoclingDocument
from docling_core.types.doc.document import DocTagsDocument
from PIL import Image

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")

img_path = "page_1.png"
with open(img_path, "rb") as f:
    b64_img = base64.b64encode(f.read()).decode("utf-8")

resp = client.chat.completions.create(
    model="ds4sd/SmolDocling-256M-preview",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
                {"type": "text", "text": "Convert this page to docling."},
            ],
        }
    ],
    max_tokens=4096,
    temperature=0.0,
)

doctags = resp.choices[0].message.content
doctags_doc = DocTagsDocument.from_doctags_and_image_pairs([doctags], [Image.open(img_path)])
doc = DoclingDocument(name="Document")
doc.load_from_doctags(doctags_doc)
print(doc.export_to_markdown())
```

---

## 5. Practical Tips for Rented GPUs

- **High concurrency**: Because the model is only 256M parameters, vLLM can batch dozens of PDF pages concurrently on a single 24 GB GPU.
- **Stop billing when done**: Download your converted `.md` / `.json` files via `scp` and destroy the instance when finished so per-minute billing stops immediately.

---

## Links

- Deploy a GPU instance: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)
- Current GPU tiers & pricing: [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)
