# Using CloudGPU with PydanticAI (Python)

We're the CloudGPU team. This guide shows how to connect [PydanticAI](https://github.com/pydantic/pydantic-ai) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or to a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect PydanticAI to CloudGPU Model API (OpenAI-Compatible)

Install `pydantic-ai`:

```bash
pip install -U pydantic-ai
```

Set `CLOUDGPU_API_KEY` and configure `OpenAIProvider` with `https://api.cloudgpu.app/v1`:

```python
import os
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

model = OpenAIChatModel(
    model_name="<model-id-from-cloudgpu-api>",
    provider=OpenAIProvider(
        base_url="https://api.cloudgpu.app/v1",
        api_key=os.environ["CLOUDGPU_API_KEY"],
    ),
)

agent = Agent(model, system_prompt="Be concise and factual.")
result = agent.run_sync("Explain why KV cache grows with context length in two sentences.")
print(result.output)
```

Replace `<model-id-from-cloudgpu-api>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).

## Option 2: Connect PydanticAI to Self-Hosted vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `OpenAIProvider` at your vLLM or Ollama OpenAI-compatible endpoint:

```python
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

model = OpenAIChatModel(
    model_name="<served-model-name>",
    provider=OpenAIProvider(
        base_url="http://<your-instance-host>:<port>/v1",
        api_key="EMPTY",
    ),
)

agent = Agent(model)
result = agent.run_sync("Summarize the output of nvidia-smi.")
print(result.output)
```

## Troubleshooting

- **404 on chat requests:** Make sure `base_url` ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm `CLOUDGPU_API_KEY` has no trailing whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
