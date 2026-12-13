# Running BGE-Reranker-v2-M3 on a Rented NVIDIA GPU

> *Disclosure: We're the CloudGPU team. This guide works on any CUDA-capable Linux GPU machine (including a rented GPU on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)).*

This guide walks through serving **BAAI/bge-reranker-v2-m3** for multilingual RAG reranking on a rented NVIDIA GPU over SSH.

---

## 1. Quick VRAM Sizing

`bge-reranker-v2-m3` is a 568M-parameter multilingual cross-encoder that runs with very low VRAM and high batch throughput:

| Model / Precision | Typical VRAM (Batch 16–64) | Recommended GPU Tier |
| :--- | :--- | :--- |
| `BAAI/bge-reranker-v2-m3` (`fp16`) | ~2–4 GB | Any 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |
| `BAAI/bge-reranker-v2-gemma` (2.5B, `fp16`) | ~6–10 GB | 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |

> Check current GPU availability and per-minute rates on the [CloudGPU pricing page](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed).

---

## 2. Environment Setup

SSH into your GPU instance and create a clean Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install FlagEmbedding fastapi uvicorn
```

Verify CUDA is visible:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. Serve a Rerank API (`rerank_server.py`)

Save the following script as `rerank_server.py`:

```python
from fastapi import FastAPI
from pydantic import BaseModel
from FlagEmbedding import FlagReranker

app = FastAPI()
reranker = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=True)

class RerankRequest(BaseModel):
    query: str
    documents: list[str]
    top_n: int = 5

@app.post("/v1/rerank")
def rerank(req: RerankRequest):
    pairs = [[req.query, doc] for doc in req.documents]
    scores = reranker.compute_score(pairs, normalize=True)
    if isinstance(scores, float):
        scores = [scores]
    ranked = sorted(
        [{"index": i, "score": float(s), "document": req.documents[i]} for i, s in enumerate(scores)],
        key=lambda x: x["score"],
        reverse=True,
    )
    return {"results": ranked[: req.top_n]}
```

Start the server:

```bash
uvicorn rerank_server:app --host 0.0.0.0 --port 8000
```

Test it:

```bash
curl -s http://127.0.0.1:8000/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How does per-minute GPU billing work?",
    "documents": [
      "Per-minute billing has a 1-minute minimum and stops when the instance is destroyed.",
      "PyTorch 2.5 adds CUDA 12.4 wheel support."
    ],
    "top_n": 2
  }'
```

---

## 4. Practical Tips for Rented GPUs

- **Co-locate with embeddings**: Because `bge-reranker-v2-m3` uses ~2–4 GB VRAM in `fp16`, you can co-locate it with `BAAI/bge-m3` on the same 16–24 GB GPU for a self-contained RAG retrieval node.
- **Stop billing when done**: Destroy the instance after batch evaluation or indexing jobs finish so per-minute billing stops immediately.

---

## Links

- Deploy a GPU instance: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)
- Current GPU tiers & pricing: [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)
