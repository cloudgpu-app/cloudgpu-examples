# vLLM Hybrid Mamba + Attention KV Cache Serving on a Rented GPU

Serve hybrid state-space + attention models (such as Jamba, Granite-4, and Qwen3-Next) on a rented GPU with vLLM's hybrid KV cache manager and prefix-caching configuration.

> Maintained by the CloudGPU team. Estimate model weights and hybrid KV cache budgets before renting with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).

## Prerequisites

- A rented Linux GPU instance with CUDA 12.x and 24 GB-80 GB VRAM (e.g. RTX 4090, L40S, A100, H100).
- `vllm` installed (`pip install -U vllm`).

## 1. Launch vLLM for Hybrid Models

```bash
vllm serve ibm-granite/granite-4.0-h-tiny \
  --host 0.0.0.0 \
  --port 8000 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 32768 \
  --enable-chunked-prefill
```

If your model disables prefix caching on recurrent/Mamba groups, pass `--no-enable-prefix-caching` explicitly to avoid unnecessary prefix-cache coordinator overhead.

## 2. Verify with the OpenAI-Compatible Endpoint

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")

resp = client.chat.completions.create(
    model="ibm-granite/granite-4.0-h-tiny",
    messages=[{"role": "user", "content": "Compare Mamba state memory vs attention KV cache growth with sequence length."}],
    max_tokens=256,
)
print(resp.choices[0].message.content)
```

## Operational Notes

- Hybrid models scale KV memory much more slowly with context length than pure-attention models, making them well-suited for high-concurrency long-context workloads on 24 GB-48 GB GPUs.
- Monitor `vllm:kv_cache_usage_perc` on `/metrics` to tune `--max-num-seqs` without triggering preemption.
