# Run Aphrodite Engine on a Rented CloudGPU Instance

Serve quantized open-weight LLMs (AWQ, GPTQ, EXL2, GGUF, FP8) with an OpenAI-compatible HTTP API using [Aphrodite Engine](https://github.com/PygmalionAI/aphrodite-engine) on a rented GPU from [CloudGPU](https://cloudgpu.app/rent-gpu?utm_source=github&utm_medium=github&utm_campaign=v4).

## 1. Size VRAM Before Renting

Check weight memory, KV cache, and quantization headroom before picking a GPU tier using the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) (100 open-weight models, no signup) or the local [`vram-preflight-cli`](../vram-preflight-cli/).

## 2. Launch a GPU Instance

1. Pick an available GPU tier and container image on the [CloudGPU Deploy page](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Review live rates and billing rules on [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, stops when destroyed).
3. Connect to your instance via SSH once it is running.

## 3. Install and Start Aphrodite Engine

```bash
pip install -U aphrodite-engine
```

Launch an OpenAI-compatible server (example using Qwen2.5-7B-Instruct on a single GPU):

```bash
aphrodite run Qwen/Qwen2.5-7B-Instruct \
  --host 0.0.0.0 \
  --port 2242 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90
```

### Common Sizing Flags

- **Multi-GPU tensor parallelism**: add `--tensor-parallel-size 2` (or `4` / `8` to match your rented GPU count).
- **FP8 KV cache**: add `--kv-cache-dtype fp8` on supported GPUs to reduce KV cache VRAM for longer contexts or higher concurrency.

## 4. Call the Endpoint from Any OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://<YOUR_INSTANCE_HOST>:2242/v1",
    api_key="EMPTY",
)

resp = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": "Explain AWQ quantization in two sentences."}],
)
print(resp.choices[0].message.content)
```

Or verify with `curl`:

```bash
curl http://<YOUR_INSTANCE_HOST>:2242/v1/models
```

## 5. Clean Up When Done

Destroy the instance from the CloudGPU console or API when your session finishes — billing stops when the instance is destroyed. See [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) for current billing details.
