# vLLM Disaggregated Prefill & Decode on a Multi-GPU Rented Instance

> Disclosure: We're the CloudGPU team. This guide uses [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)) as the reference rented GPU environment, and the commands work on any 2+ GPU Linux instance with CUDA and PyTorch.

Long-prompt prefill requests can stall token generation for active decode users sharing the same GPU. **Disaggregated prefill** splits the two phases across dedicated GPUs—one worker handles compute-bound prefill and transfers KV cache blocks to a separate decode worker—keeping inter-token latency (ITL) predictable under mixed traffic.

## 1. VRAM Planning

| Model size | Disaggregated topology | Typical VRAM | Notes |
| --- | --- | --- | --- |
| 7B–8B LLM | 1x GPU Prefill (`kv_producer`) + 1x GPU Decode (`kv_consumer`) | 2x 24 GB | Both GPUs hold model weights; decode GPU focuses VRAM on active KV streams |
| 14B–32B LLM | 1x GPU Prefill + 1x GPU Decode (FP8/AWQ) | 2x 48–80 GB | Ideal for long-context RAG + low-jitter streaming |
| 70B LLM | 2x GPU TP Prefill + 2x GPU TP Decode | 4x 80 GB | Keep both instances on the same node for high-bandwidth KV transfer |

Check current multi-GPU options on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) or estimate memory budgets with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install vllm httpx uvicorn fastapi
```

Verify at least 2 GPUs are visible:

```bash
nvidia-smi --list-gpus
```

## 3. Launch Prefill (`GPU 0`) and Decode (`GPU 1`) Workers

Start each worker in its own `tmux` window with `P2pNcclConnector` (for intra-node GPU-to-GPU KV transfer):

```bash
# Window 1 — Prefill producer on GPU 0 (port 8100)
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen2.5-7B-Instruct \
  --served-model-name qwen25-7b \
  --dtype bfloat16 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.85 \
  --kv-transfer-config '{"kv_connector":"P2pNcclConnector","kv_role":"kv_producer","kv_rank":0,"kv_parallel_size":2}' \
  --port 8100
```

```bash
# Window 2 — Decode consumer on GPU 1 (port 8200)
CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen2.5-7B-Instruct \
  --served-model-name qwen25-7b \
  --dtype bfloat16 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.85 \
  --kv-transfer-config '{"kv_connector":"P2pNcclConnector","kv_role":"kv_consumer","kv_rank":1,"kv_parallel_size":2}' \
  --port 8200
```

## 4. Minimal Disaggregated Proxy (`proxy.py`)

A lightweight FastAPI proxy sends each request to the prefill worker with `max_tokens: 1` (triggering KV transfer), then forwards the full generation request to the decode worker:

```python
import httpx
from fastapi import FastAPI, Request

app = FastAPI()
PREFILL_URL = "http://127.0.0.1:8100/v1/chat/completions"
DECODE_URL = "http://127.0.0.1:8200/v1/chat/completions"

@app.post("/v1/chat/completions")
async def chat_completions(req: Request):
    payload = await req.json()
    prefill_payload = {**payload, "max_tokens": 1, "stream": False}
    async with httpx.AsyncClient(timeout=120.0) as client:
        await client.post(PREFILL_URL, json=prefill_payload)
        resp = await client.post(DECODE_URL, json=payload)
    return resp.json()
```

Run the proxy on port `8000`:

```bash
uvicorn proxy:app --host 0.0.0.0 --port 8000
```

## 5. Smoke-Test the Proxy

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen25-7b",
    "messages": [{"role": "user", "content": "Explain why separating prefill and decode reduces ITL jitter in two sentences."}],
    "max_tokens": 96
  }'
```

## 6. Common Pitfalls

- **Mismatched model or `--max-model-len`**: Both prefill and decode workers must load the exact same checkpoint, dtype, and `--max-model-len` so KV block layouts match.
- **NCCL timeout on startup**: Start both `kv_producer` and `kv_consumer` within a few seconds of each other so the NCCL communicator initializes cleanly.
- **Short prompts don't benefit**: Disaggregated prefill shines on long prompts (4K–32K+ tokens) under concurrent decode load; for short single-user prompts, standard co-located serving has lower overhead.

## 7. Clean Up

Once your benchmark or serving test finishes, destroy the rented GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
