# Running Text Embeddings Inference (TEI) on a Rented Cloud GPU

Serve high-throughput embeddings and reranking models with Hugging Face **Text Embeddings Inference (TEI)** on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, an OpenAI-compatible `/v1/embeddings` endpoint, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

## 1. Pick a GPU by Embedding / Reranker Size

Embedding and reranker models are compact, so a single 16–24 GB GPU handles high-batch indexing and low-latency reranking:

| Model | Params | Approx. VRAM (FP16 + batch) | Suggested GPU VRAM |
| :--- | :--- | :--- | :--- |
| `BAAI/bge-large-en-v1.5` | 335M | ~2–3 GB | 8–16 GB+ |
| `BAAI/bge-m3` | 568M | ~3–5 GB | 16 GB+ |
| `BAAI/bge-reranker-v2-m3` | 568M | ~3–5 GB | 16 GB+ |
| `Qwen/Qwen3-Embedding-8B` | 8B | ~18–20 GB | 24 GB+ |

Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Launch TEI with Docker (CUDA)

SSH into your CloudGPU instance and start TEI on port `8080` (pick the image tag matching your GPU architecture, e.g. `cuda-1.7` for Ada/Ampere or `hopper-1.7` for Hopper):

```bash
model=BAAI/bge-m3
volume=$PWD/data

docker run --gpus all -p 8080:80 -v "$volume:/data" \
  ghcr.io/huggingface/text-embeddings-inference:cuda-1.7 \
  --model-id "$model" \
  --max-client-batch-size 64
```

Verify the server is ready:

```bash
curl -sS http://127.0.0.1:8080/health
```

## 3. Query via the OpenAI Python SDK

From your local machine (through an SSH tunnel `ssh -L 8080:127.0.0.1:8080 root@<instance-ip>`) or directly on the instance:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="not-needed")

resp = client.embeddings.create(
    model="BAAI/bge-m3",
    input=[
        "How much VRAM does a 70B model need at 4-bit quantization?",
        "Per-minute GPU billing stops as soon as the instance is destroyed.",
    ],
)
print("Embeddings returned:", len(resp.data), "dim:", len(resp.data[0].embedding))
```

### Reranking Endpoint

If you launch TEI with a reranker model such as `BAAI/bge-reranker-v2-m3`, call `/rerank`:

```bash
curl -sS http://127.0.0.1:8080/rerank \
  -H 'Content-Type: application/json' \
  -d '{"query":"GPU VRAM for 32B Q4","texts":["32B Q4 weights take ~18 GB VRAM.","Python virtual environments isolate packages."]}'
```

## 4. Clean Up When Done

Destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) once your indexing or serving run finishes — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
