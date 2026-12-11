# Using CloudGPU with Semantic Kernel (Python)

We're the CloudGPU team. This guide explains how to connect [Microsoft Semantic Kernel](https://github.com/microsoft/semantic-kernel) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or to a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect Semantic Kernel to CloudGPU Model API (OpenAI-Compatible)

Install `semantic-kernel`:

```bash
pip install -U semantic-kernel openai
```

Pass a custom `AsyncOpenAI` client pointed at `https://api.cloudgpu.app/v1` into `OpenAIChatCompletion`:

```python
import asyncio
import os
from openai import AsyncOpenAI
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion, OpenAIChatPromptExecutionSettings
from semantic_kernel.contents import ChatHistory

async def main() -> None:
    client = AsyncOpenAI(
        api_key=os.environ["CLOUDGPU_API_KEY"],
        base_url="https://api.cloudgpu.app/v1",
    )
    service = OpenAIChatCompletion(
        ai_model_id="<model-id-from-cloudgpu-api>",
        async_client=client,
    )
    history = ChatHistory()
    history.add_user_message("Summarize how 4-bit quantization reduces LLM VRAM usage.")
    reply = await service.get_chat_message_content(
        chat_history=history,
        settings=OpenAIChatPromptExecutionSettings(),
    )
    print(reply)

asyncio.run(main())
```

Replace `<model-id-from-cloudgpu-api>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).

## Option 2: Connect Semantic Kernel to Self-Hosted vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Set `base_url="http://<your-instance-host>:<port>/v1"` and `api_key="EMPTY"` in `AsyncOpenAI(...)`.

## Troubleshooting

- **404 on chat requests:** Make sure `base_url` ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm `CLOUDGPU_API_KEY` has no extra whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
