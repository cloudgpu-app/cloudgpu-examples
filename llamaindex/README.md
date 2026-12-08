# Using CloudGPU with LlamaIndex (Python)

We're the CloudGPU team. This guide shows how to connect [LlamaIndex](https://github.com/run-llama/llama_index) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or to a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect LlamaIndex to CloudGPU Model API (OpenAI-Compatible)

Install `llama-index-llms-openai-like`:

```bash
pip install -U llama-index-core llama-index-llms-openai-like
```

Set `CLOUDGPU_API_KEY` and configure `OpenAILike` with `https://api.cloudgpu.app/v1`:

```python
import os
from llama_index.llms.openai_like import OpenAILike

llm = OpenAILike(
    model="<model-id-from-cloudgpu-api>",
    api_base="https://api.cloudgpu.app/v1",
    api_key=os.environ["CLOUDGPU_API_KEY"],
    is_chat_model=True,
    temperature=0.2,
)

response = llm.complete("Explain KV cache memory scaling in two sentences.")
print(response.text)
```

Replace `<model-id-from-cloudgpu-api>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).

## Option 2: Connect LlamaIndex to Self-Hosted vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `OpenAILike` at your vLLM endpoint:

```python
from llama_index.llms.openai_like import OpenAILike

llm = OpenAILike(
    model="<served-model-name>",
    api_base="http://<your-instance-host>:<port>/v1",
    api_key="EMPTY",
    is_chat_model=True,
)
```

## Troubleshooting

- **404 on chat requests:** Make sure `api_base` ends with `/v1` (not `/v1/chat/completions`) and `is_chat_model=True` is set.
- **401 / 403 errors:** Confirm your CloudGPU API key has no extra whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
