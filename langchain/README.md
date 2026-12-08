# Using CloudGPU with LangChain (Python)

We're the CloudGPU team. This guide shows how to connect [LangChain](https://github.com/langchain-ai/langchain) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or to a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect LangChain to CloudGPU Model API (OpenAI-Compatible)

Install `langchain-openai`:

```bash
pip install -U langchain-openai
```

Set `CLOUDGPU_API_KEY` and point `ChatOpenAI` at `https://api.cloudgpu.app/v1`:

```python
import os
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="<model-id-from-cloudgpu-api>",
    api_key=os.environ["CLOUDGPU_API_KEY"],
    base_url="https://api.cloudgpu.app/v1",
    temperature=0.2,
)

response = llm.invoke("Explain KV cache memory scaling in two sentences.")
print(response.content)
```

Replace `<model-id-from-cloudgpu-api>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).

## Option 2: Connect LangChain to Self-Hosted vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `ChatOpenAI` at your vLLM endpoint:

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="<served-model-name>",
    api_key="EMPTY",
    base_url="http://<your-instance-host>:<port>/v1",
)
```

## Troubleshooting

- **404 on chat requests:** Make sure `base_url` ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm your CloudGPU API key has no extra whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
