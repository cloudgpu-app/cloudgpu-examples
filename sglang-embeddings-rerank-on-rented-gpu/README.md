# SGLang Embeddings & Reranking Server on a Rented GPU

> Disclosure: We're the CloudGPU team. This guide uses [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)) as the reference rented GPU environment, and the commands work on any single-GPU Linux instance with CUDA and PyTorch.

SGLang's `--is-embedding` mode serves dense embedding models (such as `BAAI/bge-m3`, `intfloat/e5-mistral-7b-instruct`, or `Qwen/Qwen3-Embedding-8B`) behind an OpenAI-compatible `/v1/embeddings` endpoint with continuous batching for high-throughput RAG indexing.

## 1. VRAM Planning

| Embedding model size | Serving config | Typical VRAM | Notes |
| --- | --- | --- | --- |
| 0.6B–1.5B (e.g. `bge-m3`, `Qwen3-Embedding-0.6B`) | BF16 (`--is-embedding`) | 4–8 GB | High batch throughput even on entry-level 16–24 GB GPUs |
| 4B–8B (e.g. `Qwen3-Embedding-8B`, `e5-mistral-7b-instruct`) | BF16 (`--is-embedding`) | 16–24 GB | Set `--mem-fraction-static 0.85` for large indexing batches |
| Co-located Embedding + Reranker | Two `sglang.launch_server` processes on separate ports | 24–48 GB | Split `--mem-fraction-static` (e.g. `0.40` + `0.40`) on one GPU |

Check current GPU options on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) or estimate memory budgets with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "sglang[all]" openai
```

Verify CUDA visibility:

```bash
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Launch the SGLang Embedding Server

Run inside `tmux` so an SSH disconnect does not stop the server:

```bash
tmux new -s sglang-embed
source .venv/bin/activate

python3 -m sglang.launch_server \
  --model-path BAAI/bge-m3 \
  --is-embedding \
  --dtype bfloat16 \
  --mem-fraction-static 0.80 \
  --port 30000
```

Wait until `curl -s http://127.0.0.1:30000/health` returns `200`.

## 4. Call `/v1/embeddings` with the OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:30000/v1", api_key="EMPTY")

texts = [
    "KV cache memory scales linearly with context length and batch size.",
    "Per-minute GPU billing stops as soon as the instance is destroyed.",
]

resp = client.embeddings.create(model="BAAI/bge-m3", input=texts)
for i, item in enumerate(resp.data):
    print(f"Doc {i}: dim={len(item.embedding)}, first3={item.embedding[:3]}")
```

## 5. Common Pitfalls

- **Forgetting `--is-embedding`**: Without `--is-embedding`, SGLang attempts causal-LM text generation and rejects `/v1/embeddings` calls.
- **Input exceeds model max tokens**: Truncate or chunk documents to the embedding model's context limit (for example `8192` tokens for `bge-m3`, `512` for older BERT-based encoders) before sending batch requests.
- **Co-locating two servers on one GPU**: Always lower `--mem-fraction-static` (such as `0.40` each) so the second process does not OOM during startup.

## 6. Clean Up

Once your vector indexing job finishes, destroy the rented GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
