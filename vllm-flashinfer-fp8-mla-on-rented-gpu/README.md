# vLLM FlashInfer + FP8 MLA Serving on Rented GPUs

Serve Multi-Head Latent Attention (MLA) models such as DeepSeek-V3 and DeepSeek-R1 on rented Hopper/Blackwell GPUs with vLLM's FlashInfer backend and FP8 weights/KV cache.

> Maintained by the CloudGPU team. Estimate multi-GPU VRAM and KV cache capacity before renting with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).

## Prerequisites

- A rented Linux multi-GPU instance with NVIDIA Hopper (H100/H200) or Blackwell GPUs and CUDA 12.4+.
- `vllm` and `flashinfer-python` installed (`pip install -U vllm flashinfer-python`).

## 1. Launch vLLM with FlashInfer MLA

```bash
VLLM_ATTENTION_BACKEND=FLASHINFER \
vllm serve deepseek-ai/DeepSeek-R1 \
  --tensor-parallel-size 8 \
  --enable-chunked-prefill \
  --gpu-memory-utilization 0.90 \
  --max-model-len 65536 \
  --host 0.0.0.0 \
  --port 8000
```

For distilled or smaller checkpoints on a single 48 GB–80 GB GPU:

```bash
VLLM_ATTENTION_BACKEND=FLASHINFER \
vllm serve deepseek-ai/DeepSeek-R1-Distill-Qwen-32B \
  --kv-cache-dtype fp8 \
  --calculate-kv-scales \
  --enable-prefix-caching \
  --gpu-memory-utilization 0.90 \
  --max-model-len 32768 \
  --host 0.0.0.0 \
  --port 8000
```

## 2. Verify with the OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")

resp = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
    messages=[{"role": "user", "content": "Why does MLA shrink KV cache footprint compared to standard MHA?"}],
    max_tokens=256,
)
print(resp.choices[0].message.content)
```

## Troubleshooting

- **JIT kernel compilation on first request**: FlashInfer compiles CUDA kernels on first use; warm up with a single short request before sending production traffic.
- **FP8 KV cache accuracy check**: Run a short domain eval after enabling `--kv-cache-dtype fp8` and fall back to `--kv-cache-dtype auto` if long-context recall degrades.
