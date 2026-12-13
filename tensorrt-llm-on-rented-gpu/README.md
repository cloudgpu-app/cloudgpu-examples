# Run TensorRT-LLM (`trtllm-serve`) on a Rented CloudGPU Instance

Serve open-weight LLMs with an OpenAI-compatible HTTP API using [NVIDIA TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) (`trtllm-serve`) on a rented GPU from [CloudGPU](https://cloudgpu.app/rent-gpu?utm_source=github&utm_medium=github&utm_campaign=v4).

## 1. Size VRAM Before Renting

Check weight memory, KV cache, and quantization headroom before choosing a GPU tier using the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) (100 open-weight models, no signup) or the local [`vram-preflight-cli`](../vram-preflight-cli/).

## 2. Launch a GPU Instance

1. Pick an available GPU tier and container image on the [CloudGPU Deploy page](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Review live rates and billing rules on [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, stops when destroyed).
3. Connect to your instance via SSH once it is running.

## 3. Install and Start `trtllm-serve`

```bash
pip install -U tensorrt_llm
```

Launch an OpenAI-compatible server directly from a Hugging Face model ID (example using Qwen2.5-7B-Instruct on a single GPU):

```bash
trtllm-serve Qwen/Qwen2.5-7B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --tp_size 1 \
  --max_batch_size 32
```

### Common Sizing Flags

- **Multi-GPU tensor parallelism**: set `--tp_size 2` (or `4` / `8` to match your rented GPU count).
- **KV cache headroom**: pass `--kv_cache_free_gpu_memory_fraction 0.85` to control how much free VRAM is reserved for KV cache.

## 4. Call the OpenAI-Compatible Endpoint

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://<YOUR_INSTANCE_HOST>:8000/v1",
    api_key="EMPTY",
)

resp = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": "Explain in-flight batching in two sentences."}],
)
print(resp.choices[0].message.content)
```

Or check health with `curl`:

```bash
curl http://<YOUR_INSTANCE_HOST>:8000/health
```

## 5. Clean Up When Done

Destroy the instance from the CloudGPU console or API when your session finishes — billing stops when the instance is destroyed. See [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) for current billing details.
