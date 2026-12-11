# Using CloudGPU with Zed Editor

We're the CloudGPU team. This guide explains how to connect [Zed](https://zed.dev) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`), add [CloudGPU MCP](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4) as a context server, or connect Zed to a self-hosted vLLM/Ollama server on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)
- MCP setup documentation: [CloudGPU MCP Docs](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect Zed to CloudGPU Model API (`settings.json`)

Open Zed settings (`~/.config/zed/settings.json`) and add an OpenAI-compatible provider entry:

```json
{
  "language_models": {
    "openai_compatible": {
      "CloudGPU": {
        "api_url": "https://api.cloudgpu.app/v1",
        "available_models": [
          {
            "name": "<model-id-from-cloudgpu-api>",
            "display_name": "CloudGPU Model",
            "max_tokens": 128000
          }
        ]
      }
    }
  }
}
```

- Replace `<model-id-from-cloudgpu-api>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).
- Enter your `CLOUDGPU_API_KEY` in Zed's Agent Panel provider settings (or export it in your environment as required by your Zed version).

## Option 2: Add CloudGPU MCP as a Zed Context Server

In `~/.config/zed/settings.json`, add `cloudgpu` under `context_servers`:

```json
{
  "context_servers": {
    "cloudgpu": {
      "command": {
        "path": "npx",
        "args": ["-y", "cloudgpu-mcp"]
      }
    }
  }
}
```

Complete the browser OAuth approval when prompted (no API key needs to be pasted into chat). See [https://cloudgpu.app/docs/mcp](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4) for remote Streamable HTTP setup (`https://cloudgpu.app/mcp`).

## Option 3: Connect Zed to Self-Hosted vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `api_url` in `language_models.openai_compatible` to `http://<your-instance-host>:<port>/v1`.

## Troubleshooting

- **404 on chat requests:** Make sure `api_url` ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm your `CLOUDGPU_API_KEY` has no extra whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
