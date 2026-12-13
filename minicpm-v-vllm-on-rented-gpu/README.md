# Running MiniCPM-V (vLLM) on a Rented NVIDIA GPU

> *Disclosure: We're the CloudGPU team. This guide works on any CUDA-capable Linux GPU machine (including a rented GPU on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)).*

This guide walks through serving **MiniCPM-V 2.6** (`openbmb/MiniCPM-V-2_6`) as a self-hosted, OpenAI-compatible vision-language API using **vLLM** on a rented NVIDIA GPU over SSH.

---

## 1. Quick VRAM Sizing

MiniCPM-V 2.6 is an 8B-parameter multimodal model supporting high-resolution images, multi-image inputs, and video frames:

| Model / Precision | Typical VRAM (weights + KV cache) | Recommended GPU Tier |
| :--- | :--- | :--- |
| `openbmb/MiniCPM-V-2_6` (`bf16` / `fp16`) | ~18–22 GB | 24 GB+ (e.g., RTX 4090 / A10G / L40S) |
| `openbmb/MiniCPM-V-2_6-int4` (AWQ / GPTQ 4-bit) | ~8–12 GB | 16–24 GB (e.g., L4 / RTX 4090 / A10G) |

> Check current GPU availability and per-minute rates on the [CloudGPU pricing page](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed).

---

## 2. Environment Setup

SSH into your GPU instance and install vLLM:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "vllm>=0.6.6" pillow requests
```

---

## 3. Start the vLLM Server

```bash
vllm serve openbmb/MiniCPM-V-2_6 \
  --trust-remote-code \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --host 0.0.0.0 \
  --port 8000
```

---

## 4. Query the OpenAI-Compatible Endpoint

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")

with open("sample.png", "rb") as f:
    b64_img = base64.b64encode(f.read()).decode("utf-8")

resp = client.chat.completions.create(
    model="openbmb/MiniCPM-V-2_6",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Extract all key metrics from this chart as JSON."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
            ],
        }
    ],
    max_tokens=512,
)
print(resp.choices[0].message.content)
```

---

## 5. Practical Tips for Rented GPUs

- **24 GB GPUs**: Keep `--max-model-len 4096` or `8192` and `--limit-mm-per-prompt image=4` if processing multi-image batches so KV cache stays within VRAM.
- **Stop billing when done**: Destroy the instance after your batch job finishes so per-minute billing stops immediately.

---

## Links

- Deploy a GPU instance: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)
- Current GPU tiers & pricing: [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)
