# Running Infinity (High-Throughput Embeddings & Reranking) on a Rented Cloud GPU

Serve embeddings, rerankers, and CLIP models with **Infinity** (`infinity_emb`) on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, an OpenAI-compatible `/embeddings` endpoint, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

## 1. Pick a GPU by Model Size

Infinity supports dynamic batching with PyTorch / Optimum / FlashAttention on CUDA and can serve multiple models from a single process:

| Model | Params | Approx. VRAM (FP16 + batch) | Suggested GPU VRAM |
| :--- | :--- | :--- | :--- |
| `BAAI/bge-small-en-v1.5` | 33M | ~1 GB | 8 GB+ |
| `BAAI/bge-m3` | 568M | ~3–5 GB | 16 GB+ |
| `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` | ~1.1B combined | ~6–8 GB | 16–24 GB |
| `Qwen/Qwen3-Embedding-8B` | 8B | ~18–20 GB | 24 GB+ |

Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Install Infinity

SSH into your CloudGPU instance and create an isolated environment:

```bash
python3 -m venv ~/infinity-env
source ~/infinity-env/bin/activate
pip install --upgrade pip
pip install "infinity-emb[all]"
```

Verify CUDA visibility:

```bash
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
```

## 3. Start the Server

Launch both an embedding model and a reranker on port `7997`:

```bash
infinity_emb v2 \
  --model-id BAAI/bge-m3 \
  --model-id BAAI/bge-reranker-v2-m3 \
  --port 7997 \
  --device cuda \
  --dtype fp16
```

## 4. Query via the OpenAI Python SDK

From your local machine (through an SSH tunnel `ssh -L 7997:127.0.0.1:7997 root@<instance-ip>`) or directly on the instance:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:7997", api_key="not-needed")

resp = client.embeddings.create(
    model="BAAI/bge-m3",
    input=[
        "Estimate VRAM before launching a rented GPU instance.",
        "Dynamic batching improves embedding throughput on CUDA.",
    ],
)
print("Vectors:", len(resp.data), "dim:", len(resp.data[0].embedding))
```

Call `/rerank` for cross-encoder scoring:

```bash
curl -sS http://127.0.0.1:7997/rerank \
  -H 'Content-Type: application/json' \
  -d '{"model":"BAAI/bge-reranker-v2-m3","query":"GPU billing model","documents":["Per-minute billing stops when the instance is destroyed.","Python venv isolates dependencies."]}'
```

## 5. Clean Up When Done

Destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) once your indexing or serving run finishes — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
