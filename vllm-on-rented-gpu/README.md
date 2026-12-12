# Run vLLM on a Rented CloudGPU Instance

Serve open-weight LLMs with an OpenAI-compatible HTTP API using [vLLM](https://docs.vllm.ai/) on a rented GPU from [CloudGPU](https://cloudgpu.app/rent-gpu?utm_source=github&utm_medium=github&utm_campaign=v4).

## 1. Size VRAM Before Renting

Check weight memory, KV cache, and concurrency headroom before picking a GPU tier using the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) (100 open-weight models, no signup) or the local [`vram-preflight-cli`](../vram-preflight-cli/).

## 2. Launch a GPU Instance

1. Pick an available GPU tier and container image on the [CloudGPU Deploy page](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Review live rates and billing rules on [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, stops when destroyed).
3. Connect to your instance via SSH once it is running.

## 3. Install and Start vLLM

```bash
pip install -U vllm
```

Launch an OpenAI-compatible server (example using Qwen2.5-7B-Instruct on a single GPU):

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype auto \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90
```

### Common Sizing Flags

- **Tighter VRAM / higher concurrency**: add `--kv-cache-dtype fp8` on GPUs that support FP8 KV cache, or lower `--max-model-len` and `--max-num-seqs`.
- **Multi-GPU tensor parallelism**: add `--tensor-parallel-size 2` (or `4` / `8` to match your rented GPU count).
- **Tool calling / structured outputs**: enable `--enable-auto-tool-choice --tool-call-parser hermes` (use the parser matching your model).

## 4. Call the Endpoint from Any OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://<YOUR_INSTANCE_HOST>:8000/v1",
    api_key="EMPTY",
)

resp = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": "Explain PagedAttention in two sentences."}],
)
print(resp.choices[0].message.content)
```

Or verify with `curl`:

```bash
curl http://<YOUR_INSTANCE_HOST>:8000/v1/models
```

## 5. Clean Up When Done

Destroy the instance from the CloudGPU console or API when your batch or serving session finishes — billing stops when the instance is destroyed. See [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) for current billing details.
