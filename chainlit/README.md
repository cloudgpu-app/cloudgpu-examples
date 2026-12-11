# Using CloudGPU with Chainlit

We're the CloudGPU team. This guide explains how to configure [Chainlit](https://github.com/Chainlit/chainlit) (Python conversational AI and agent UI framework) to call CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or a self-hosted vLLM/Ollama GPU instance.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Use CloudGPU Model API with Chainlit

Install Chainlit and the Python OpenAI-compatible client:

```sh
pip install chainlit openai
```

Export your CloudGPU API key and model ID (replace `<model-id>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4), such as DeepSeek, Kimi, GLM, MiniMax, or Qwen models):

```sh
export CLOUDGPU_API_KEY="your-cloudgpu-api-key"
export CLOUDGPU_MODEL="<model-id>"
```

Create `app.py` with streaming chat responses:

```python
import os
import chainlit as cl
from openai import AsyncOpenAI

client = AsyncOpenAI(
    base_url=os.getenv("CLOUDGPU_BASE_URL", "https://api.cloudgpu.app/v1"),
    api_key=os.environ["CLOUDGPU_API_KEY"],
)
MODEL = os.environ["CLOUDGPU_MODEL"]


@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("history", [])


@cl.on_message
async def on_message(message: cl.Message):
    history = cl.user_session.get("history", [])
    history.append({"role": "user", "content": message.content})

    reply = cl.Message(content="")
    await reply.send()

    stream = await client.chat.completions.create(
        model=MODEL,
        messages=history,
        stream=True,
    )
    async for chunk in stream:
        delta = chunk.choices[0].delta.content or ""
        if delta:
            await reply.stream_token(delta)

    await reply.update()
    history.append({"role": "assistant", "content": reply.content})
    cl.user_session.set("history", history)
```

Run the Chainlit app:

```sh
chainlit run app.py -w
```

## Option 2: Self-Host vLLM or Ollama on a Rented GPU

For dedicated throughput, private workloads, or custom fine-tuned weights:

1. Estimate the VRAM required for your model, quantization, context window, and concurrency with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `CLOUDGPU_BASE_URL` and `CLOUDGPU_API_KEY` at your rented instance:
   - **vLLM:** `export CLOUDGPU_BASE_URL="http://<your-instance-host>:<port>/v1"` and `export CLOUDGPU_API_KEY="EMPTY"`
   - **Ollama (OpenAI-compatible):** `export CLOUDGPU_BASE_URL="http://<your-instance-host>:<port>/v1"` and `export CLOUDGPU_API_KEY="ollama"`
4. Destroy the GPU instance when your session is finished so billing stops immediately.

## Troubleshooting

- **401 / 403 errors:** Confirm `CLOUDGPU_API_KEY` is exported in the same shell where `chainlit run` starts and your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
- **MCP tool integration:** Chainlit also supports connecting to Streamable HTTP MCP servers; see [CloudGPU MCP docs](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4) if you want your Chainlit agent to manage GPU instances via MCP.
