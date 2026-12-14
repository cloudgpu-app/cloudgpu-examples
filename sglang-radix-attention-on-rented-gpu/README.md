# High-Throughput Prefix Caching with SGLang RadixAttention on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

SGLang's **RadixAttention** automatically caches and reuses KV cache across requests that share common prefixes — such as long system prompts, few-shot examples, multi-turn agent histories, or shared RAG documents — using a radix tree. This guide shows how to launch an SGLang server on a rented GPU and verify prefix-cache reuse.

---

## 1. GPU & VRAM Guidelines

RadixAttention keeps historical KV cache blocks in unused GPU VRAM until evicted by LRU, so extra VRAM headroom directly improves prefix hit rates under concurrency.

| Model Size | Precision | Suggested GPU |
| :--- | :---: | :--- |
| 7B – 8B | BF16 / FP16 | Single 24 GB GPU (e.g., RTX 4090) |
| 14B – 32B | BF16 / FP8 | Single 48 GB (L40S) or 80 GB (H100) GPU |
| 70B | FP8 / AWQ | Single 80 GB GPU (H100) or 2× 48 GB GPUs (`--tp 2`) |

Check live GPU availability and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) or launch directly from [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see `/pricing`).

---

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "sglang[all]>=0.4.3"
```

---

## 3. Launch SGLang with RadixAttention

RadixAttention is enabled by default in `sglang.launch_server`. Tune `--mem-fraction-static` to reserve VRAM for the radix KV cache pool:

```bash
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-7B-Instruct \
  --host 0.0.0.0 \
  --port 30000 \
  --mem-fraction-static 0.88 \
  --chunked-prefill-size 8192 \
  --context-length 16384
```

For multi-GPU 70B FP8 serving on 2× 48 GB GPUs:

```bash
python3 -m sglang.launch_server \
  --model-path neuralmagic/Meta-Llama-3.1-70B-Instruct-FP8 \
  --tp 2 \
  --host 0.0.0.0 \
  --port 30000 \
  --mem-fraction-static 0.88
```

---

## 4. Verify Prefix Cache Reuse

Send two requests sharing the same long system prompt and compare Time-To-First-Token (TTFT):

```python
import time
import urllib.request
import json

URL = "http://localhost:30000/v1/chat/completions"
SHARED_SYSTEM = "You are a concise technical assistant. " + ("Context block. " * 400)

def ask(question: str):
    payload = json.dumps({
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "messages": [
            {"role": "system", "content": SHARED_SYSTEM},
            {"role": "user", "content": question},
        ],
        "max_tokens": 64,
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(URL, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode())
    dt = time.perf_counter() - t0
    print(f"{dt:.3f}s | {data['choices'][0]['message']['content'][:80]}")

ask("Summarize the role in one sentence.")
ask("List two key responsibilities in bullet points.")
```

The second request reuses the cached system-prompt KV blocks from the radix tree, avoiding redundant prefill compute.

---

## 5. Inspect Cache Hit Metrics

SGLang exposes Prometheus metrics at `/metrics` when launched with `--enable-metrics`:

```bash
curl -s http://localhost:30000/metrics | grep -E "cache_hit_rate|num_used_tokens"
```

---

## 6. Quick Troubleshooting

- **OOM during CUDA graph capture**: Lower `--mem-fraction-static` from `0.88` to `0.80` or pass `--disable-cuda-graph` while debugging.
- **Low cache hit rate**: Ensure the shared prefix (system prompt + tool definitions) is byte-identical across requests and placed at the beginning of the `messages` array before any per-request timestamps or user IDs.

---

## Clean Up

When you finish benchmarking or serving, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
