# Using CloudGPU with Promptfoo

We're the CloudGPU team. This guide explains how to connect [Promptfoo](https://github.com/promptfoo/promptfoo) (open-source LLM evaluation, prompt testing, and red-teaming framework) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or to a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Evaluate Against CloudGPU Model API

Set your API key in the environment:

```sh
export CLOUDGPU_API_KEY="your-cloudgpu-api-key"
```

Create a `promptfooconfig.yaml` using Promptfoo's OpenAI-compatible provider format (replace `<model-id>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4), such as DeepSeek, Kimi, GLM, MiniMax, or Qwen models):

```yaml
description: "CloudGPU API evaluation"

prompts:
  - "Summarize the following text in 2 bullet points: {{text}}"

providers:
  - id: "openai:chat:<model-id>"
    config:
      apiBaseUrl: "https://api.cloudgpu.app/v1"
      apiKeyEnvar: "CLOUDGPU_API_KEY"

tests:
  - vars:
      text: "Per-minute GPU billing charges only for active runtime and stops when the instance is destroyed."
    assert:
      - type: contains
        value: "per-minute"
```

Run the evaluation:

```sh
npx promptfoo@latest eval
```

## Option 2: Evaluate Self-Hosted vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your model, quantization, context window, and concurrent evaluation requests with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `promptfooconfig.yaml` at your rented instance:
   - **vLLM:**
     ```yaml
     providers:
       - id: "openai:chat:<served-model-name>"
         config:
           apiBaseUrl: "http://<your-instance-host>:<port>/v1"
           apiKey: "EMPTY"
     ```
   - **Ollama:**
     ```yaml
     providers:
       - id: "ollama:chat:<model-tag>"
         config:
           apiBaseUrl: "http://<your-instance-host>:<port>"
     ```
4. Destroy the GPU instance when the evaluation finishes so billing stops immediately.

## Troubleshooting

- **404 on chat requests:** Make sure `apiBaseUrl` for OpenAI-compatible endpoints ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm `CLOUDGPU_API_KEY` is exported in the same shell and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
