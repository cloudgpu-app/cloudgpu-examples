# Using CloudGPU with Langfuse

We're the CloudGPU team. This guide explains how to trace calls to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or a self-hosted vLLM/Ollama GPU instance in [Langfuse](https://github.com/langfuse/langfuse), and how to configure CloudGPU as a custom LLM connection for Langfuse Playground and LLM-as-a-Judge evaluations.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Trace CloudGPU Model API Calls in Python

Install Langfuse and the OpenAI Python SDK:

```sh
pip install langfuse openai
```

Export your Langfuse and CloudGPU credentials:

```sh
export LANGFUSE_PUBLIC_KEY="pk-lf-..."
export LANGFUSE_SECRET_KEY="sk-lf-..."
export LANGFUSE_HOST="https://cloud.langfuse.com" # or your self-hosted Langfuse URL
export CLOUDGPU_API_KEY="your-cloudgpu-api-key"
```

Use `langfuse.openai.OpenAI` with `base_url="https://api.cloudgpu.app/v1"` (replace `<model-id>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4), such as DeepSeek, Kimi, GLM, MiniMax, or Qwen models):

```python
import os
from langfuse.openai import OpenAI

client = OpenAI(
    base_url="https://api.cloudgpu.app/v1",
    api_key=os.environ["CLOUDGPU_API_KEY"],
)

response = client.chat.completions.create(
    model="<model-id>",
    name="cloudgpu-traced-chat",
    messages=[
        {"role": "system", "content": "You are a concise GPU infrastructure assistant."},
        {"role": "user", "content": "Explain how FP8 KV cache reduces VRAM usage during long-context inference."},
    ],
)

print(response.choices[0].message.content)
```

## Option 2: Configure CloudGPU in Langfuse UI (Playground & Evaluators)

In your Langfuse project **Settings → LLM Connections → Add LLM Connection**:

- **Provider:** `openai` (OpenAI-compatible)
- **API Base URL:** `https://api.cloudgpu.app/v1`
- **API Key:** your `CLOUDGPU_API_KEY`
- **Custom Models:** add exact model IDs from [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 3: Self-Host vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your model, quantization, context window, and concurrency with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `base_url` (or Langfuse LLM Connection Base URL) at your rented instance:
   - **vLLM:** `http://<your-instance-host>:<port>/v1` (`api_key="EMPTY"`)
   - **Ollama:** `http://<your-instance-host>:<port>/v1` (`api_key="ollama"`)
4. Destroy the GPU instance when your evaluation or tracing run finishes so billing stops immediately.

## Troubleshooting

- **Traces not appearing in Langfuse:** Call `client.flush()` (or `langfuse.flush()`) before short-lived Python scripts exit.
- **404 on chat completions:** Ensure `base_url` ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm `CLOUDGPU_API_KEY` is set in the same environment and your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
