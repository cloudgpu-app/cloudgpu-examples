# Using CloudGPU with Arize Phoenix

We're the CloudGPU team. This guide explains how to trace calls to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or a self-hosted vLLM/Ollama GPU instance in [Arize Phoenix](https://github.com/Arize-ai/phoenix) using OpenTelemetry instrumentation.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Trace CloudGPU Model API Calls in Phoenix

Install Phoenix, the OpenInference OpenAI instrumentor, and the OpenAI Python SDK:

```sh
pip install arize-phoenix openinference-instrumentation-openai openai
```

Start a local Phoenix server in one terminal:

```sh
phoenix serve
```

Export your CloudGPU API key in another terminal:

```sh
export CLOUDGPU_API_KEY="your-cloudgpu-api-key"
```

Instrument the OpenAI Python SDK and point `base_url` to `https://api.cloudgpu.app/v1` (replace `<model-id>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4), such as DeepSeek, Kimi, GLM, MiniMax, or Qwen models):

```python
import os
from phoenix.otel import register
from openinference.instrumentation.openai import OpenAIInstrumentor
from openai import OpenAI

tracer_provider = register(
    project_name="cloudgpu-app",
    endpoint="http://localhost:6006/v1/traces",
)
OpenAIInstrumentor().instrument(tracer_provider=tracer_provider)

client = OpenAI(
    base_url="https://api.cloudgpu.app/v1",
    api_key=os.environ["CLOUDGPU_API_KEY"],
)

response = client.chat.completions.create(
    model="<model-id>",
    messages=[
        {"role": "system", "content": "You are a concise GPU infrastructure assistant."},
        {"role": "user", "content": "How much VRAM does a 32B model need at 4-bit quantization?"},
    ],
)

print(response.choices[0].message.content)
```

Open `http://localhost:6006` to inspect latency, token counts, prompts, and responses.

## Option 2: Self-Host vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your model, quantization, context window, and concurrency with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `base_url` at your rented instance:
   - **vLLM:** `http://<your-instance-host>:<port>/v1` (`api_key="EMPTY"`)
   - **Ollama:** `http://<your-instance-host>:<port>/v1` (`api_key="ollama"`)
4. Destroy the GPU instance when your tracing or evaluation session finishes so billing stops immediately.

## Troubleshooting

- **No traces in Phoenix UI:** Confirm `phoenix serve` is running and `endpoint` matches your Phoenix collector URL (`http://localhost:6006/v1/traces` by default).
- **404 on chat completions:** Ensure `base_url` ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm `CLOUDGPU_API_KEY` is exported in the same environment and your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
