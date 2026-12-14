# Running vLLM Structured JSON Outputs (xgrammar) on a Rented NVIDIA GPU

> *Disclosure: We're the CloudGPU team. This guide works on any CUDA-capable Linux GPU machine (including a rented GPU on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)).*

This guide walks through serving **schema-constrained structured JSON outputs** with **vLLM** (`--guided-decoding-backend xgrammar`) on a rented NVIDIA GPU over SSH—guaranteeing valid JSON matching a Pydantic schema for extraction and agent pipelines.

---

## 1. Quick VRAM Sizing

Guided decoding adds negligible VRAM overhead on top of the base model:

| Base Model | Precision | Typical VRAM | Recommended GPU Tier |
| :--- | :--- | :--- | :--- |
| `Qwen/Qwen2.5-7B-Instruct` | `bf16` | ~16–20 GB | 24 GB+ (e.g., RTX 4090 / A10G / L40S) |
| `Qwen/Qwen2.5-14B-Instruct` | `bf16` | ~30–36 GB | 48 GB–80 GB (e.g., A6000 / L40S / A100) |
| `Qwen/Qwen2.5-32B-Instruct-AWQ` | `int4` (AWQ) | ~20–24 GB | 24 GB+ (e.g., RTX 4090 / L40S) |

> Check current GPU availability and per-minute rates on the [CloudGPU pricing page](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed).

---

## 2. Environment Setup

SSH into your GPU instance and install vLLM + Pydantic:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "vllm>=0.7.2" pydantic openai
```

---

## 3. Start vLLM with `xgrammar` Guided Decoding

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --guided-decoding-backend xgrammar \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --host 0.0.0.0 \
  --port 8000
```

---

## 4. Request Schema-Validated JSON (`extract_json.py`)

```python
from openai import OpenAI
from pydantic import BaseModel

class Invoice(BaseModel):
    vendor: str
    invoice_number: str
    total_usd: float
    line_items: list[str]

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")

resp = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[
        {"role": "system", "content": "Extract invoice fields from the text."},
        {
            "role": "user",
            "content": "Invoice #INV-2048 from Acme Compute for 3x GPU hours ($42.50) and storage ($5.00). Total: $47.50.",
        },
    ],
    extra_body={"guided_json": Invoice.model_json_schema()},
    temperature=0.0,
)

parsed = Invoice.model_validate_json(resp.choices[0].message.content)
print(parsed.model_dump_json(indent=2))
```

---

## 5. Practical Tips for Rented GPUs

- **High-throughput extraction jobs**: Batch hundreds of documents concurrently against vLLM's continuous batching engine so the GPU stays utilized, then save results to JSONL.
- **Stop billing when done**: Download your extracted outputs via `scp` and destroy the instance when finished so per-minute billing stops immediately.

---

## Links

- Deploy a GPU instance: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)
- Current GPU tiers & pricing: [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)
