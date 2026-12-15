# vLLM Automatic Prefix Caching for Multi-Turn Chat on a Rented Cloud GPU

Cut time-to-first-token (TTFT) on multi-turn chat and agent loops by enabling vLLM's Automatic Prefix Caching (`--enable-prefix-caching`), which reuses KV-cache blocks for shared system prompts and conversation history across turns.

*We're the CloudGPU team. This guide works on any Linux GPU host running vLLM with Python 3.10+.*

---

## 1. Size Your GPU Before Renting

Prefix caching keeps recently used KV blocks warm in VRAM until evicted by LRU. Before renting a GPU, estimate model weights + KV cache for your target context length and concurrency with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator).

On [CloudGPU](https://cloudgpu.app), instances use per-minute billing (1-minute minimum, stops when destroyed — see [cloudgpu.app/pricing](https://cloudgpu.app/pricing) for current rates and availability).

---

## 2. Launch vLLM with Prefix Caching Enabled

```bash
pip install vllm openai
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --enable-prefix-caching \
  --gpu-memory-utilization 0.90 \
  --max-model-len 16384 \
  --api-key "${VLLM_API_KEY:-local-dev-key}"
```

---

## 3. Keep the Prompt Prefix Byte-Identical

Prefix caching matches token blocks from the beginning of the prompt. To maximize cache hits:

- Put static system instructions, tool schemas, and few-shot examples at the very start of `messages`.
- Avoid inserting per-request timestamps or random request IDs into the system prompt.
- Append new user turns and tool outputs only at the end of `messages`.

Quick verification script (`test_prefix_cache.py`):

```python
import os
import time
from openai import OpenAI

client = OpenAI(
    base_url=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
    api_key=os.environ.get("VLLM_API_KEY", "local-dev-key"),
)
MODEL = os.environ.get("VLLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")

SYSTEM_PROMPT = "You are a concise infrastructure assistant. " * 200  # ~1.6K tokens


def timed_turn(user_msg: str) -> float:
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        max_tokens=32,
        temperature=0.0,
    )
    dt = time.perf_counter() - t0
    print(f"elapsed={dt:.3f}s | reply={resp.choices[0].message.content!r}")
    return dt


if __name__ == "__main__":
    timed_turn("Summarize what KV cache does in one sentence.")
    timed_turn("Summarize what paged attention does in one sentence.")
```

---

## 4. Check Prefix Cache Hit Rate

Query vLLM's `/metrics` endpoint to confirm KV blocks are being reused:

```bash
curl -s http://127.0.0.1:8000/metrics | grep -E "prefix_cache_hit|gpu_cache_usage"
```

When you finish testing, destroy the GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [cloudgpu.app/pricing](https://cloudgpu.app/pricing)).
