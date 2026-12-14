# llama.cpp (`llama-server`) Embeddings & Reranking on a Rented GPU

We're the CloudGPU team. This guide shows how to serve GGUF embedding and cross-encoder reranker models with `llama-server` on a rented GPU instance for RAG pipelines over HTTP.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## 1. Launch an embedding server (`--embeddings`)

```bash
./build/bin/llama-server \
  -m /path/to/bge-m3-Q8_0.gguf \
  --embeddings \
  --pooling mean \
  -ngl 99 \
  -c 8192 \
  -ub 8192 \
  --host 0.0.0.0 \
  --port 8081
```

> Match `--pooling` (`mean`, `cls`, or `last`) to the embedding model card. Setting `-ub` (physical batch size) equal to `-c` lets `llama-server` encode long chunks in a single pass.

### Call `/v1/embeddings` (OpenAI-compatible)

```bash
curl http://127.0.0.1:8081/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "model": "bge-m3",
    "input": [
      "Per-minute GPU billing stops when an instance is destroyed.",
      "Estimate VRAM requirements before launching a model."
    ]
  }'
```

## 2. Launch a reranker server (`--reranking`)

```bash
./build/bin/llama-server \
  -m /path/to/bge-reranker-v2-m3-Q8_0.gguf \
  --reranking \
  --pooling rank \
  -ngl 99 \
  -c 4096 \
  -ub 4096 \
  --host 0.0.0.0 \
  --port 8082
```

### Call `/v1/rerank`

```bash
curl http://127.0.0.1:8082/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "model": "bge-reranker-v2-m3",
    "query": "How do I estimate GPU VRAM for a 70B model?",
    "top_n": 2,
    "documents": [
      "Use a VRAM calculator to estimate weights and KV cache memory.",
      "Configure Prometheus scraping intervals for Grafana dashboards."
    ]
  }'
```

## 3. Running both on one GPU

Embedding and reranker GGUF models are typically under 1–2 GB each in `Q8_0`, so both `llama-server` processes can share a single GPU on different ports (`8081` and `8082`).

## Cleanup

Destroy the instance when finished so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
