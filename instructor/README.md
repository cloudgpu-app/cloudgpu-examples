# Using CloudGPU with Instructor

We're the CloudGPU team. This guide explains how to connect [Instructor](https://github.com/567-labs/instructor) (Python structured outputs for LLMs built on Pydantic) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or to a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Use CloudGPU Model API

Install Instructor and the OpenAI Python SDK:

```sh
pip install instructor openai pydantic
```

Export your API key:

```sh
export CLOUDGPU_API_KEY="your-cloudgpu-api-key"
```

Create a script that points `openai.OpenAI` at `https://api.cloudgpu.app/v1` and wraps it with `instructor.from_openai(...)` (replace `<model-id>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4), such as DeepSeek, Kimi, GLM, MiniMax, or Qwen models):

```python
import os
import instructor
from openai import OpenAI
from pydantic import BaseModel


class GpuWorkload(BaseModel):
    task: str
    min_vram_gb: int
    quantization: str


base_client = OpenAI(
    base_url="https://api.cloudgpu.app/v1",
    api_key=os.environ["CLOUDGPU_API_KEY"],
)
client = instructor.from_openai(base_client, mode=instructor.Mode.JSON)

result = client.chat.completions.create(
    model="<model-id>",
    response_model=GpuWorkload,
    messages=[
        {
            "role": "user",
            "content": "Extract the workload: running a 32B model at 4-bit quantization needs at least 24 GB VRAM.",
        }
    ],
)

print(result.model_dump_json(indent=2))
```

## Option 2: Self-Host vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your model, quantization, context window, and concurrency with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `base_url` at your rented instance:
   - **vLLM:** `base_url="http://<your-instance-host>:<port>/v1"`, `api_key="EMPTY"`, `mode=instructor.Mode.JSON` (or `instructor.Mode.TOOLS` if tool calling is enabled on your vLLM server).
   - **Ollama:** `base_url="http://<your-instance-host>:<port>/v1"`, `api_key="ollama"`, `mode=instructor.Mode.JSON`.
4. Destroy the GPU instance when your batch extraction job finishes so billing stops immediately.

## Troubleshooting

- **Validation or tool-call schema errors:** Switch between `instructor.Mode.JSON` and `instructor.Mode.MD_JSON` depending on whether the chosen model supports strict JSON mode or tool calling.
- **404 on chat completions:** Make sure `base_url` ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm `CLOUDGPU_API_KEY` is set in the same environment and your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
