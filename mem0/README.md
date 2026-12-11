# Using CloudGPU with Mem0

We're the CloudGPU team. This guide explains how to connect [Mem0](https://github.com/mem0ai/mem0) (open-source memory layer for AI agents) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or to a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect Mem0 to CloudGPU Model API

Install Mem0:

```sh
pip install mem0ai
```

Set your API key and configure Mem0's `openai` LLM provider with `openai_base_url` pointing to CloudGPU (replace `<model-id>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4), such as DeepSeek, Kimi, GLM, MiniMax, or Qwen models):

```python
import os
from mem0 import Memory

config = {
    "llm": {
        "provider": "openai",
        "config": {
            "model": "<model-id>",
            "api_key": os.environ["CLOUDGPU_API_KEY"],
            "openai_base_url": "https://api.cloudgpu.app/v1",
            "temperature": 0.1,
        },
    }
}

m = Memory.from_config(config)
m.add("User prefers running vLLM with FP8 KV cache on 24GB GPUs.", user_id="dev-1")
results = m.search("What GPU setup does the user prefer?", user_id="dev-1")
print(results)
```

## Option 2: Connect Mem0 to Self-Hosted vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point Mem0 at your rented instance:
   - **vLLM:** Use `"provider": "openai"` with `"openai_base_url": "http://<your-instance-host>:<port>/v1"`, `"api_key": "EMPTY"`, and `"model": "<served-model-name>"`.
   - **Ollama:** Use `"provider": "ollama"` with `"ollama_base_url": "http://<your-instance-host>:<port>"` and `"model": "<model-tag>"`.

## Troubleshooting

- **404 on chat requests:** Make sure `openai_base_url` ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm `CLOUDGPU_API_KEY` has no extra whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
