# Using CloudGPU with Outlines (Structured Outputs)

We're the CloudGPU team. This guide explains how to use [Outlines](https://github.com/dottxt-ai/outlines) for structured JSON / Pydantic generation with CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or with a self-hosted vLLM server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect Outlines to CloudGPU Model API (OpenAI-Compatible)

Install `outlines`, `openai`, and `pydantic`:

```bash
pip install -U outlines openai pydantic
```

```python
import os
import openai
import outlines
from pydantic import BaseModel

class GpuSizing(BaseModel):
    model_name: str
    min_vram_gb: int
    recommended_quantization: str

client = openai.OpenAI(
    api_key=os.environ["CLOUDGPU_API_KEY"],
    base_url="https://api.cloudgpu.app/v1",
)

model = outlines.from_openai(client, "<model-id-from-cloudgpu-api>")
result = model(
    "Recommend a GPU VRAM budget for running a 32B LLM at 4-bit quantization.",
    GpuSizing,
)
print(result)
```

Replace `<model-id-from-cloudgpu-api>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).

## Option 2: Connect Outlines to Self-Hosted vLLM on a Rented GPU

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `openai.OpenAI(base_url="http://<your-instance-host>:<port>/v1", api_key="EMPTY")` into `outlines.from_openai(...)`.

## Troubleshooting

- **404 on chat requests:** Make sure `base_url` ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm `CLOUDGPU_API_KEY` has no extra whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
