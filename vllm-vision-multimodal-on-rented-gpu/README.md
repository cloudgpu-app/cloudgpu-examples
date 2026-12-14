# Serve Vision-Language Models with vLLM Multimodal API on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

vLLM serves Vision-Language Models (VLMs) like **Qwen2.5-VL** and **Pixtral** through the standard OpenAI-compatible `/v1/chat/completions` `image_url` format, accepting both HTTPS image URLs and base64 data URIs. This guide covers launching a multimodal server on a rented GPU and bounding image token memory.

---

## 1. GPU & VRAM Requirements

High-resolution images expand into hundreds or thousands of visual tokens, increasing both prefill compute and KV cache usage.

| Model | Precision | Suggested GPU |
| :--- | :---: | :--- |
| `Qwen/Qwen2.5-VL-7B-Instruct` | BF16 | Single 24 GB GPU (e.g., RTX 4090) |
| `mistralai/Pixtral-12B-2409` | BF16 | Single 48 GB (L40S) or 80 GB (H100) GPU |
| `Qwen/Qwen2.5-VL-72B-Instruct` (FP8/AWQ) | FP8 / AWQ | Single 80 GB (H100) or 2× 48 GB GPUs (`-tp 2`) |

Check live GPU availability and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) or launch directly from [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see `/pricing`).

---

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "vllm>=0.7.2" qwen-vl-utils pillow
```

---

## 3. Launch vLLM with Multimodal Limits

Cap the number of images per prompt and bound pixel resolution so oversized images do not trigger OOM:

```bash
vllm serve Qwen/Qwen2.5-VL-7B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 8192 \
  --limit-mm-per-prompt image=4 \
  --mm-processor-kwargs '{"min_pixels": 200704, "max_pixels": 1003520}' \
  --gpu-memory-utilization 0.90
```

---

## 4. Send a Base64 Image Request (Python)

```python
import base64
import json
import urllib.request
from pathlib import Path

img_b64 = base64.b64encode(Path("sample.png").read_bytes()).decode("ascii")

payload = json.dumps({
    "model": "Qwen/Qwen2.5-VL-7B-Instruct",
    "messages": [{
        "role": "user",
        "content": [
            {"type": "text", "text": "Extract all key-value fields visible in this image as JSON."},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
        ],
    }],
    "max_tokens": 512,
    "temperature": 0.1,
}).encode()

req = urllib.request.Request(
    "http://localhost:8000/v1/chat/completions",
    data=payload,
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req) as resp:
    print(json.loads(resp.read().decode())["choices"][0]["message"]["content"])
```

---

## 5. Quick Troubleshooting

- **OOM on 4K screenshots / multi-page scans**: Lower `max_pixels` in `--mm-processor-kwargs` (e.g., `602112`) or resize images client-side before base64 encoding.
- **Remote image URL fetch blocked**: Pass base64 `data:image/...;base64,...` URIs instead of external URLs if the container does not have outbound access to your image host.

---

## Clean Up

When you finish testing or serving, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
