# Using CloudGPU with CAMEL-AI

We're the CloudGPU team. This guide explains how to connect [CAMEL-AI](https://github.com/camel-ai/camel) (Python multi-agent framework) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or to a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Use CloudGPU Model API

Install CAMEL-AI:

```sh
pip install camel-ai
```

Export your API key:

```sh
export CLOUDGPU_API_KEY="your-cloudgpu-api-key"
```

Create a `ChatAgent` backed by `ModelPlatformType.OPENAI_COMPATIBLE_MODEL` pointing at `https://api.cloudgpu.app/v1` (replace `<model-id>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4), such as DeepSeek, Kimi, GLM, MiniMax, or Qwen models):

```python
import os
from camel.agents import ChatAgent
from camel.models import ModelFactory
from camel.types import ModelPlatformType

model = ModelFactory.create(
    model_platform=ModelPlatformType.OPENAI_COMPATIBLE_MODEL,
    model_type="<model-id>",
    url="https://api.cloudgpu.app/v1",
    api_key=os.environ["CLOUDGPU_API_KEY"],
    model_config_dict={"temperature": 0.2, "max_tokens": 512},
)

agent = ChatAgent(
    system_message="You are a concise GPU infrastructure assistant.",
    model=model,
)

response = agent.step("List the main components of LLM inference VRAM usage.")
print(response.msgs[0].content)
```

## Option 2: Self-Host vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your model, quantization, context window, and concurrency with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `url` at your rented instance:
   - **vLLM:** `url="http://<your-instance-host>:<port>/v1"`, `api_key="EMPTY"`, `model_type="<served-model-name>"`
   - **Ollama:** `url="http://<your-instance-host>:<port>/v1"`, `api_key="ollama"`, `model_type="<ollama-model-tag>"`
4. Destroy the GPU instance when your multi-agent run finishes so billing stops immediately.

## Troubleshooting

- **404 on chat completions:** Make sure `url` ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm `CLOUDGPU_API_KEY` is set in the same environment and your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
