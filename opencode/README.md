# Using CloudGPU with OpenCode (Terminal AI Coding Agent)

We're the CloudGPU team. This guide explains how to connect [OpenCode](https://github.com/opencode-ai/opencode) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`), add [CloudGPU MCP](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4) for agent-driven GPU rental, or point OpenCode at a self-hosted vLLM/Ollama server on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)
- MCP setup documentation: [CloudGPU MCP Docs](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect OpenCode to CloudGPU Model API (OpenAI-Compatible)

Add a custom OpenAI-compatible provider in your `opencode.json` (project root or `~/.config/opencode/opencode.json`):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "cloudgpu": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "CloudGPU",
      "options": {
        "baseURL": "https://api.cloudgpu.app/v1",
        "apiKey": "{env:CLOUDGPU_API_KEY}"
      },
      "models": {
        "<model-id-from-cloudgpu-api>": {
          "name": "CloudGPU Model"
        }
      }
    }
  }
}
```

- Replace `<model-id-from-cloudgpu-api>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).
- Export `CLOUDGPU_API_KEY` before launching `opencode`.

## Option 2: Add CloudGPU MCP to OpenCode (Rent & Manage GPUs from Terminal)

In `opencode.json`, register `cloudgpu-mcp` under `mcp`:

```json
{
  "mcp": {
    "cloudgpu": {
      "type": "local",
      "command": ["npx", "-y", "cloudgpu-mcp"],
      "enabled": true
    }
  }
}
```

Complete the browser OAuth approval when prompted (no API key needs to be pasted into chat). See [https://cloudgpu.app/docs/mcp](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4) for remote Streamable HTTP setup and optional agent rules.

## Option 3: Point OpenCode at Self-Hosted vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `baseURL` in `opencode.json` to `http://<your-instance-host>:<port>/v1` (with `"apiKey": "EMPTY"`).

## Troubleshooting

- **404 on chat requests:** Make sure `baseURL` ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm `CLOUDGPU_API_KEY` has no extra whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
