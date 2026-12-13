# Running ColPali / ColQwen2 on a Rented NVIDIA GPU

> *Disclosure: We're the CloudGPU team. This guide works on any CUDA-capable Linux GPU machine (including a rented GPU on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)).*

This guide walks through running **ColQwen2** (`vidore/colqwen2-v1.0`) for visual document retrieval—indexing PDF pages directly as images without brittle OCR/chunking pipelines—on a rented NVIDIA GPU over SSH.

---

## 1. Quick VRAM Sizing

ColQwen2 (based on Qwen2-VL-2B) and ColPali (based on PaliGemma-3B) fit comfortably on a single 16–24 GB GPU in `bf16`:

| Model | Precision | Typical VRAM (Batch 4–8 pages) | Recommended GPU Tier |
| :--- | :--- | :--- | :--- |
| `vidore/colqwen2-v1.0` (~2.2B) | `bf16` | ~6–10 GB | Any 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |
| `vidore/colpali-v1.3` (~3B) | `bf16` | ~8–12 GB | Any 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |

> Check current GPU availability and per-minute rates on the [CloudGPU pricing page](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed).

---

## 2. Environment Setup

SSH into your GPU instance and create a clean Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install colpali-engine pillow pdf2image
```

Verify CUDA is visible:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. Embed Pages & Score Queries (`run_colqwen2.py`)

Save the following script as `run_colqwen2.py`:

```python
import torch
from PIL import Image
from colpali_engine.models import ColQwen2, ColQwen2Processor

model_name = "vidore/colqwen2-v1.0"
model = ColQwen2.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="cuda:0",
).eval()
processor = ColQwen2Processor.from_pretrained(model_name)

images = [Image.open("page_1.png").convert("RGB"), Image.open("page_2.png").convert("RGB")]
queries = [
    "What is the total revenue in Q3?",
    "Show the architecture diagram for the inference server.",
]

batch_images = processor.process_images(images).to(model.device)
batch_queries = processor.process_queries(queries).to(model.device)

with torch.no_grad():
    image_embeddings = model(**batch_images)
    query_embeddings = model(**batch_queries)

scores = processor.score_multi_vector(query_embeddings, image_embeddings)
print("Query x Page similarity matrix:\n", scores)
```

Run it:

```bash
python3 run_colqwen2.py
```

---

## 4. Practical Tips for Rented GPUs

- **Batch PDF indexing**: Render PDFs to PNGs with `pdf2image` (`poppler-utils`), embed in batches of 8–16 pages on a 24 GB GPU, and save the multi-vector embeddings to disk or a vector store (e.g., Qdrant / Vespa).
- **Stop billing when done**: Download your saved index/embeddings via `scp` and destroy the instance when finished so per-minute billing stops immediately.

---

## Links

- Deploy a GPU instance: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)
- Current GPU tiers & pricing: [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)
