# Using CloudGPU with LiteLLM (SDK & Proxy)

We're the CloudGPU team. This guide explains how to route requests through [LiteLLM](https://github.com/BerriAI/litellm) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or to a self-hosted vLLM/Ollama server on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: LiteLLM Python SDK

```bash
pip install -U litellm
```

```python
import os
from litellm import completion

resp = completion(
    model="openai/<model-id-from-cloudgpu-api>",
    api_base="https://api.cloudgpu.app/v1",
    api_key=os.environ["CLOUDGPU_API_KEY"],
    messages=[{"role": "user", "content": "Summarize GQA vs. MLA KV cache sizing."}],
)
print(resp.choices[0].message.content)
```

Replace `<model-id-from-cloudgpu-api>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).

## Option 2: LiteLLM Proxy (`config.yaml`)

```yaml
model_list:
  - model_name: cloudgpu-chat
    litellm_params:
      model: openai/<model-id-from-cloudgpu-api>
      api_base: https://api.cloudgpu.app/v1
      api_key: os.environ/CLOUDGPU_API_KEY
```

Start the proxy:

```bash
litellm --config config.yaml --port 4000
```

## Option 3: Route LiteLLM to Self-Hosted vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `api_base` in `config.yaml` to `http://<your-instance-host>:<port>/v1` (with `model: openai/<served-model-name>` and `api_key: EMPTY`).

## Troubleshooting

- **404 on chat requests:** Make sure `api_base` ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm your CloudGPU API key has no extra whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
