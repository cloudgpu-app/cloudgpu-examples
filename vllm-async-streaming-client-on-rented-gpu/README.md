# vLLM Async Streaming Client on a Rented Cloud GPU

Connect a Python `asyncio` application to a vLLM OpenAI-compatible server running on a rented GPU, streaming tokens over Server-Sent Events (SSE) with bounded concurrency, timeouts, and graceful retries.

*We're the CloudGPU team. This guide works on any Linux GPU host running vLLM with Python 3.10+.*

---

## 1. Size Your GPU Before Renting

Concurrent streaming requests keep multiple KV-cache sequences resident in VRAM at the same time. Before renting a GPU, estimate weights + concurrent KV cache + runtime overhead with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator).

On [CloudGPU](https://cloudgpu.app), instances use per-minute billing (1-minute minimum, stops when destroyed — see [cloudgpu.app/pricing](https://cloudgpu.app/pricing) for current rates and availability).

---

## 2. Start the vLLM Server

```bash
pip install vllm openai
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 8192 \
  --api-key "${VLLM_API_KEY:-local-dev-key}"
```

Verify readiness:

```bash
curl -s http://127.0.0.1:8000/v1/models -H "Authorization: Bearer ${VLLM_API_KEY:-local-dev-key}"
```

---

## 3. Run the Async Streaming Client

Create `async_stream_client.py`:

```python
import asyncio
import os
from openai import AsyncOpenAI

client = AsyncOpenAI(
    base_url=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
    api_key=os.environ.get("VLLM_API_KEY", "local-dev-key"),
    timeout=60.0,
    max_retries=2,
)

MODEL = os.environ.get("VLLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")


async def stream_one(idx: int, prompt: str, sem: asyncio.Semaphore) -> str:
    async with sem:
        chunks: list[str] = []
        stream = await client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=256,
            temperature=0.3,
            stream=True,
        )
        async for event in stream:
            delta = event.choices[0].delta.content
            if delta:
                chunks.append(delta)
        text = "".join(chunks)
        print(f"[req {idx}] {len(text)} chars")
        return text


async def main() -> None:
    prompts = [
        "Explain paged KV cache in two sentences.",
        "List three ways to reduce GPU VRAM usage during inference.",
        "Compare FP16 and FP8 KV cache trade-offs concisely.",
        "Why does max_model_len affect KV cache allocation in vLLM?",
    ]
    sem = asyncio.Semaphore(4)
    await asyncio.gather(*(stream_one(i, p, sem) for i, p in enumerate(prompts)))


if __name__ == "__main__":
    asyncio.run(main())
```

Run it:

```bash
python3 async_stream_client.py
```

---

## 4. Production Checklist

- **Cap concurrency with `asyncio.Semaphore`:** Match your semaphore limit to the GPU's KV-cache headroom so requests don't queue indefinitely.
- **Set explicit timeouts:** Pass `timeout=60.0` (or your SLA budget) to `AsyncOpenAI` so stalled connections fail fast.
- **Teardown after batch/dev runs:** Destroy the GPU instance when finished so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [cloudgpu.app/pricing](https://cloudgpu.app/pricing)).
