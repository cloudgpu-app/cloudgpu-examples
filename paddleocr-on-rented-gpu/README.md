# Running PaddleOCR (GPU) on a Rented NVIDIA GPU

> *Disclosure: We're the CloudGPU team. This guide works on any CUDA-capable Linux GPU machine (including a rented GPU on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)).*

This guide walks through running **PaddleOCR** with GPU acceleration for high-throughput multilingual OCR (text detection, recognition, and orientation classification) on a rented NVIDIA GPU over SSH.

---

## 1. Quick VRAM Sizing

PaddleOCR's PP-OCRv4 / PP-OCRv5 pipelines are lightweight in VRAM, making them well-suited for high-throughput batch document processing on single rented GPUs:

| Pipeline | Precision | Typical VRAM | Recommended GPU Tier |
| :--- | :--- | :--- | :--- |
| PP-OCRv4 / PP-OCRv5 (single worker) | `fp32` / `fp16` | ~2–4 GB | Any 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |
| Multi-worker batch OCR (4–8 workers) | `fp16` | ~8–16 GB | 24 GB+ GPU (e.g., RTX 4090 / A10G / L40S) |

> Check current GPU availability and per-minute rates on the [CloudGPU pricing page](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed).

---

## 2. Environment Setup

SSH into your GPU instance and create a clean Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Install PaddlePaddle with CUDA 12.x support
python3 -m pip install paddlepaddle-gpu==3.0.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu123/
pip install paddleocr
```

Verify PaddlePaddle sees the GPU:

```bash
python3 -c "import paddle; print('CUDA compiled:', paddle.is_compiled_with_cuda(), 'Devices:', paddle.device.cuda.device_count())"
```

---

## 3. Run GPU-Accelerated OCR (`run_paddleocr.py`)

Save the following script as `run_paddleocr.py`:

```python
import json
from pathlib import Path
from paddleocr import PaddleOCR

ocr = PaddleOCR(
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=True,
    device="gpu:0",
    lang="en",  # change to "ch", "japan", "korean", etc. as needed
)

input_dir = Path("images")
results = []

for img_path in sorted(input_dir.glob("*.png")):
    out = ocr.predict(str(img_path))
    lines = []
    for res in out:
        for text, score in zip(res.get("rec_texts", []), res.get("rec_scores", [])):
            lines.append({"text": text, "score": float(score)})
    results.append({"file": img_path.name, "lines": lines})

Path("ocr_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Processed {len(results)} images -> ocr_results.json")
```

Run it:

```bash
mkdir -p images
# copy your .png files into images/
python3 run_paddleocr.py
```

---

## 4. Practical Tips for Rented GPUs

- **Parallelize across images**: Since a single PaddleOCR worker uses ~2–4 GB of VRAM, you can split large document batches across multiple processes on a 24 GB GPU to maximize throughput.
- **Download outputs before destroying the instance**: Copy `ocr_results.json` back with `scp` and destroy the instance when finished so per-minute billing stops immediately.

---

## Links

- Deploy a GPU instance: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)
- Current GPU tiers & pricing: [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)
