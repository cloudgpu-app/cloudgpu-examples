# Run LMDeploy (TurboMind) on a Rented CloudGPU Instance

Serve open-weight LLMs and VLMs with an OpenAI-compatible HTTP API using [LMDeploy](https://github.com/InternLM/lmdeploy) (`lmdeploy serve api_server`) on a rented GPU from [CloudGPU](https://cloudgpu.app/rent-gpu?utm_source=github&utm_medium=github&utm_campaign=v4).

## 1. Size VRAM Before Renting

Check weight memory, KV cache, and quantization headroom before choosing a GPU tier using the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) (100 open-weight models, no signup) or the local [`vram-preflight-cli`](../vram-preflight-cli/).

## 2. Launch a GPU Instance

1. Pick an available GPU tier and container image on the [CloudGPU Deploy page](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Review live rates and billing rules on [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, stops when destroyed).
3. Connect to your instance via SSH once it is running.

## 3. Install and Start LMDeploy

```bash
pip install -U lmdeploy
```

Launch an OpenAI-compatible server (example using Qwen2.5-7B-Instruct on a single GPU):

```bash
lmdeploy serve api_server Qwen/Qwen2.5-7B-Instruct \
  --server-name 0.0.0.0 \
  --server-port 23333 \
  --backend turbomind \
  --session-len 8192 \
  --cache-max-entry-count 0.85
```

### Common Sizing Flags

- **Multi-GPU tensor parallelism**: add `--tp 2` (or `4` / `8` to match your rented GPU count).
- **Online KV cache quantization**: add `--quant-policy 8` (INT8 KV) or `--quant-policy 4` (INT4 KV) to fit longer contexts or higher concurrency in the same VRAM.

## 4. Call the Endpoint from Any OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://<YOUR_INSTANCE_HOST>:23333/v1",
    api_key="EMPTY",
)

resp = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": "Explain TurboMind KV cache quantization in two sentences."}],
)
print(resp.choices[0].message.content)
```

Or verify with `curl`:

```bash
curl http://<YOUR_INSTANCE_HOST>:23333/v1/models
```

## 5. Clean Up When Done

Destroy the instance from the CloudGPU console or API when your session finishes — billing stops when the instance is destroyed. See [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) for current billing details.
