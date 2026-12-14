# Serve Embeddings & Rerankers with vLLM on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

vLLM supports dedicated embedding (`--task embed`) and cross-encoder reranking (`--task score`) models over `/v1/embeddings` and `/v1/score`, letting RAG pipelines run high-throughput dense retrieval and reranking on a single rented GPU.

---

## 1. GPU & VRAM Requirements

Embedding and reranker models are compact (0.3B–8B parameters) and run comfortably on a single 24 GB GPU with large batch sizes.

| Model | Task | Precision | Suggested GPU |
| :--- | :--- | :---: | :--- |
| `BAAI/bge-m3` | Dense Embeddings | FP16 / BF16 | Single 24 GB GPU (e.g., RTX 4090) |
| `BAAI/bge-reranker-v2-m3` | Cross-Encoder Rerank | FP16 / BF16 | Single 24 GB GPU (e.g., RTX 4090) |
| `intfloat/e5-mistral-7b-instruct` | 7B Embeddings | BF16 | Single 24 GB or 48 GB GPU |

Check live GPU availability and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) or launch directly from [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see `/pricing`).

---

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "vllm>=0.7.2"
```

---

## 3. Serve an Embedding Model (`/v1/embeddings`)

```bash
vllm serve BAAI/bge-m3 \
  --task embed \
  --host 0.0.0.0 \
  --port 8000 \
  --gpu-memory-utilization 0.85
```

Test with `curl`:

```bash
curl http://localhost:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "model": "BAAI/bge-m3",
    "input": [
      "How much VRAM does Qwen2.5-7B need in FP8?",
      "Per-minute GPU rental for batch embedding jobs."
    ]
  }'
```

---

## 4. Serve a Cross-Encoder Reranker (`/v1/score`)

```bash
vllm serve BAAI/bge-reranker-v2-m3 \
  --task score \
  --host 0.0.0.0 \
  --port 8001 \
  --gpu-memory-utilization 0.85
```

Test scoring a query against candidate passages:

```bash
curl http://localhost:8001/v1/score \
  -H "Content-Type: application/json" \
  -d '{
    "model": "BAAI/bge-reranker-v2-m3",
    "text_1": "What GPU is recommended for 70B FP8 inference?",
    "text_2": [
      "A single 80 GB H100 or 2x 48 GB L40S GPUs can serve 70B FP8.",
      "Sourdough bread requires a 24-hour cold ferment."
    ]
  }'
```

---

## 5. Quick Troubleshooting

- **Co-locating embed + rerank on one 24 GB GPU**: Set `--gpu-memory-utilization 0.40` on each server process so both fit side-by-side without OOM.
- **Long document truncation**: Pass `--max-model-len 8192` for `BAAI/bge-m3` if your chunks exceed the default token length.

---

## Clean Up

When your batch indexing or evaluation finishes, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
