# llama.cpp Server Parallel Slots & Continuous Batching on a Rented Cloud GPU

Configure `llama-server` with parallel decoding slots (`-np`) and unified KV-cache splitting (`-c`) so a single rented GPU serves multiple concurrent requests with continuous batching and an OpenAI-compatible API.

*We're the CloudGPU team. This guide works on any Linux GPU host with CUDA and a built `llama-server` binary.*

---

## 1. Size Your GPU Before Renting

In `llama-server`, `-c` specifies the **total** KV cache across all slots, so each slot receives `c / np` tokens of context. Before renting a GPU, estimate model weights + total KV cache + runtime overhead with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator).

On [CloudGPU](https://cloudgpu.app), instances use per-minute billing (1-minute minimum, stops when destroyed — see [cloudgpu.app/pricing](https://cloudgpu.app/pricing) for current rates and availability).

---

## 2. Launch `llama-server` with Parallel Slots

Example: 4 concurrent slots with 8,192 tokens per slot (`-c 32768 -np 4`), full GPU offload (`-ngl 99`), Flash Attention (`-fa`), and Q8_0 KV cache to save VRAM:

```bash
./llama-server \
  -m /models/Qwen2.5-7B-Instruct-Q4_K_M.gguf \
  --host 0.0.0.0 \
  --port 8080 \
  -ngl 99 \
  -fa \
  -ctk q8_0 \
  -ctv q8_0 \
  -np 4 \
  -c 32768 \
  --cont-batching \
  --metrics
```

---

## 3. Verify Concurrent Requests & Slot Metrics

Inspect active slots:

```bash
curl -s http://127.0.0.1:8080/slots | python3 -m json.tool | head -n 30
```

Send 4 parallel OpenAI-compatible requests:

```python
import asyncio
from openai import AsyncOpenAI

client = AsyncOpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")


async def ask(i: int) -> None:
    resp = await client.chat.completions.create(
        model="local-gguf",
        messages=[{"role": "user", "content": f"Give one tip for GPU batching (#{i})."}],
        max_tokens=80,
    )
    print(f"[slot {i}] {resp.choices[0].message.content.strip()}")


async def main() -> None:
    await asyncio.gather(*(ask(i) for i in range(4)))


asyncio.run(main())
```

---

## 4. Practical Tuning Tips

- **Check per-slot context:** Always set `-c` to `desired_context_per_user * np`; otherwise each slot gets silently truncated to `c / np`.
- **Save KV VRAM:** Combine `-fa` with `-ctk q8_0 -ctv q8_0` to roughly halve KV cache memory compared to FP16.
- **Monitor throughput:** Scrape `http://127.0.0.1:8080/metrics` for `llamacpp:requests_processing` and `llamacpp:tokens_predicted_seconds_total`.
- **Clean teardown:** Destroy the GPU instance when finished so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [cloudgpu.app/pricing](https://cloudgpu.app/pricing)).
