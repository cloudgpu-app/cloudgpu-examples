# Using CloudGPU with Browser Use

We're the CloudGPU team. This guide explains how to connect [Browser Use](https://github.com/browser-use/browser-use) (Python AI browser automation agent) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or point Browser Use at a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect Browser Use to CloudGPU Model API

Install `browser-use` and point `ChatOpenAI` at CloudGPU's OpenAI-compatible endpoint:

```python
import asyncio
import os
from browser_use import Agent, ChatOpenAI

llm = ChatOpenAI(
    model="YOUR_CLOUDGPU_MODEL_ID",  # check https://cloudgpu.app/api for live IDs
    base_url="https://api.cloudgpu.app/v1",
    api_key=os.environ["CLOUDGPU_API_KEY"],
)

async def main():
    agent = Agent(
        task="Open https://cloudgpu.app/gpu-vram-calculator and list the available GPU presets.",
        llm=llm,
    )
    result = await agent.run()
    print(result.final_result())

asyncio.run(main())
```

Replace `YOUR_CLOUDGPU_MODEL_ID` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).

## Option 2: Connect Browser Use to Self-Hosted vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `ChatOpenAI` at your rented instance:
   - For **vLLM**: `base_url="http://<your-instance-host>:<port>/v1"`, `api_key="EMPTY"` (if authentication is not enabled on your instance).
   - For **Ollama**: `base_url="http://<your-instance-host>:<port>/v1"`, `api_key="ollama"`.

## Troubleshooting

- **404 on chat requests:** Make sure `base_url` ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm `CLOUDGPU_API_KEY` is exported without extra whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
