# SGLang Data-Parallel Router (`sglang-router`) on Rented GPUs

We're the CloudGPU team. This guide shows how to run multiple SGLang worker processes behind `sglang-router` on a multi-GPU rented instance for cache-aware load balancing and higher aggregate throughput.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## Why use `sglang-router` instead of Tensor Parallelism alone

When a model already fits comfortably on a single GPU, replicating it across GPUs with Data Parallelism (DP) and routing requests via `sglang-router` avoids cross-GPU all-reduce overhead and preserves per-worker RadixAttention prefix caches.

## 1. Install SGLang and `sglang-router`

```bash
pip install --upgrade "sglang[all]" sglang-router
```

## 2. Launch one worker per GPU

On a 2-GPU instance, start two independent workers pinned to `CUDA_VISIBLE_DEVICES=0` and `CUDA_VISIBLE_DEVICES=1`:

```bash
CUDA_VISIBLE_DEVICES=0 python3 -m sglang.launch_server \
  --model-path <model-repo> \
  --mem-fraction-static 0.85 \
  --host 127.0.0.1 \
  --port 30001 &

CUDA_VISIBLE_DEVICES=1 python3 -m sglang.launch_server \
  --model-path <model-repo> \
  --mem-fraction-static 0.85 \
  --host 127.0.0.1 \
  --port 30002 &
```

Wait until both workers respond `200 OK` on `/health`:

```bash
curl -fsS http://127.0.0.1:30001/health && curl -fsS http://127.0.0.1:30002/health
```

## 3. Start `sglang-router` with cache-aware routing

```bash
python3 -m sglang_router.launch_router \
  --worker-urls http://127.0.0.1:30001 http://127.0.0.1:30002 \
  --policy cache_aware \
  --host 0.0.0.0 \
  --port 30000
```

### Routing policies

| Policy | When to use |
| --- | --- |
| `cache_aware` | Workloads with shared system prompts, RAG contexts, or multi-turn chats |
| `round_robin` | Uniform short prompts with no prefix overlap |
| `power_of_two` | Mixed prompt lengths where queue depth varies |

## 4. Send OpenAI-compatible requests to the router

```bash
curl http://127.0.0.1:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<model-repo>",
    "messages": [
      {"role": "user", "content": "Explain why data parallelism avoids all-reduce overhead."}
    ],
    "max_tokens": 200
  }'
```

## 5. Adding or removing workers dynamically

You can register or remove worker URLs at runtime without restarting the router:

```bash
curl -X POST "http://127.0.0.1:30000/add_worker?url=http://127.0.0.1:30003"
curl -X POST "http://127.0.0.1:30000/remove_worker?url=http://127.0.0.1:30002"
```

## Cleanup

Destroy the instance when finished so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
