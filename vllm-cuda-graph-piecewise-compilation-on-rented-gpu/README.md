# vLLM Piecewise CUDA Graphs & torch.compile on a Rented GPU

Tune vLLM V1 piecewise CUDA graphs and `torch.compile` capture sizes on rented NVIDIA GPUs to lower decode latency while keeping VRAM headroom predictable.

> Maintained by the CloudGPU team. Estimate model weights and KV cache capacity before renting with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).

## Prerequisites

- A rented Linux GPU instance with CUDA 12.x and 24 GB-80 GB VRAM (e.g. RTX 4090, L40S, A100, H100).
- `vllm` installed (`pip install -U vllm`).

## 1. Launch vLLM with Tuned Compilation & Graph Capture

Use `-O` / `--compilation-config` to cap `cudagraph_capture_sizes` when VRAM is tight, or enable piecewise CUDA graphs for mixed prefill/decode batches:

```bash
vllm serve Qwen/Qwen2.5-14B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 32768 \
  --compilation-config '{"cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64]}'
```

To debug kernel or graph-capture issues, disable CUDA graphs cleanly with `--enforce-eager` before re-enabling capture.

## 2. Verify with the OpenAI-Compatible Endpoint

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")

resp = client.chat.completions.create(
    model="Qwen/Qwen2.5-14B-Instruct",
    messages=[{"role": "user", "content": "Explain why piecewise CUDA graphs work with dynamic attention shapes."}],
    max_tokens=256,
)
print(resp.choices[0].message.content)
```

## Operational Notes

- Persist `VLLM_CACHE_ROOT` (e.g. `/workspace/.cache/vllm`) on workspace storage so `torch.compile` artifacts are reused across restarts.
- If capture OOMs on 24 GB GPUs, trim the largest entries in `cudagraph_capture_sizes` or lower `--gpu-memory-utilization` slightly (e.g. `0.85`).
