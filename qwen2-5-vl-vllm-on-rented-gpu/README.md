# Running Qwen2.5-VL (Vision-Language Model) with vLLM on a Rented Cloud GPU

Serve **Qwen2.5-VL** multimodal vision-language models with **vLLM** on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, an OpenAI-compatible `/v1/chat/completions` vision endpoint, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

## 1. Pick a GPU by Model Size

| Model | Precision | Approx. VRAM (weights + vision encoder + KV) | Suggested GPU VRAM |
| :--- | :--- | :--- | :--- |
| `Qwen/Qwen2.5-VL-7B-Instruct` | BF16 | ~18–20 GB | 24 GB |
| `Qwen/Qwen2.5-VL-32B-Instruct` | AWQ / FP8 | ~22–28 GB | 48 GB |
| `Qwen/Qwen2.5-VL-72B-Instruct` | AWQ / FP8 | ~45–55 GB | 80 GB or 2× 48 GB |

Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Install vLLM & Qwen VL Utilities

SSH into your CloudGPU instance and create an isolated environment:

```bash
python3 -m venv ~/qwenvl-env
source ~/qwenvl-env/bin/activate
pip install --upgrade pip
pip install vllm qwen-vl-utils
```

## 3. Start the OpenAI-Compatible Vision Server

Launch `vllm serve` on port `8000` (adjust `--limit-mm-per-prompt` to cap images per request):

```bash
vllm serve Qwen/Qwen2.5-VL-7B-Instruct \
  --host 127.0.0.1 \
  --port 8000 \
  --max-model-len 8192 \
  --limit-mm-per-prompt image=4
```

## 4. Query with an Image via the OpenAI Python SDK

From your local machine (through an SSH tunnel `ssh -N -L 8000:127.0.0.1:8000 root@<instance-ip>`) or directly on the instance:

```python
import base64
from pathlib import Path
from openai import OpenAI

img_b64 = base64.b64encode(Path("diagram.png").read_bytes()).decode("utf-8")

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")

resp = client.chat.completions.create(
    model="Qwen/Qwen2.5-VL-7B-Instruct",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Extract the key metrics from this chart as JSON."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
            ],
        }
    ],
    temperature=0.2,
)
print(resp.choices[0].message.content)
```

## 5. Clean Up When Done

Destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) once your workload finishes — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
