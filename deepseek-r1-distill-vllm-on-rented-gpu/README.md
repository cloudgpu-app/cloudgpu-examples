# Running DeepSeek-R1-Distill with vLLM Reasoning Parser on a Rented Cloud GPU

Serve **DeepSeek-R1-Distill** reasoning models with **vLLM** (`--enable-reasoning --reasoning-parser deepseek_r1`) on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, separated `reasoning_content` / `content` fields over an OpenAI-compatible API, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

## 1. Pick a GPU by Model Size

| Model | Precision | Approx. VRAM (weights + 16K KV) | Suggested GPU VRAM |
| :--- | :--- | :--- | :--- |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | BF16 | ~16–18 GB | 24 GB |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B` | BF16 | ~30–34 GB | 48 GB (or 24 GB with AWQ/FP8) |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B` | AWQ / FP8 | ~22–28 GB | 48 GB (or 1× 80 GB in BF16) |
| `deepseek-ai/DeepSeek-R1-Distill-Llama-70B` | AWQ / FP8 | ~42–52 GB | 80 GB or 2× 48 GB |

Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Install vLLM

SSH into your CloudGPU instance and create an isolated environment:

```bash
python3 -m venv ~/r1-vllm-env
source ~/r1-vllm-env/bin/activate
pip install --upgrade pip
pip install vllm
```

## 3. Launch vLLM with the DeepSeek-R1 Reasoning Parser

Start the server on localhost port `8000`:

```bash
vllm serve deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --host 127.0.0.1 \
  --port 8000 \
  --enable-reasoning \
  --reasoning-parser deepseek_r1 \
  --max-model-len 16384
```

## 4. Read Both `reasoning_content` and Final `content`

From your local machine (through an SSH tunnel `ssh -N -L 8000:127.0.0.1:8000 root@<instance-ip>`) or directly on the instance:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")

resp = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    messages=[{"role": "user", "content": "A GPU has 24 GB VRAM. A 14B model in Q4 uses ~8 GB for weights. Roughly how much remains for KV cache and activations?"}],
    temperature=0.6,
)

msg = resp.choices[0].message
print("=== Reasoning ===\n", getattr(msg, "reasoning_content", ""))
print("\n=== Answer ===\n", msg.content)
```

## 5. Clean Up When Done

Destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) once your workload finishes — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
