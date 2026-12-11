# Using CloudGPU with OpenHands

We're the CloudGPU team. This guide explains how to connect [OpenHands](https://github.com/All-Hands-AI/OpenHands) (software engineering agent) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`), add [CloudGPU MCP](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4) for agent-driven GPU rental, or run OpenHands against a self-hosted vLLM/Ollama server on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)
- MCP setup documentation: [CloudGPU MCP Docs](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect OpenHands to CloudGPU Model API

In OpenHands **Settings → LLM → Advanced**, or via environment variables when launching OpenHands in Docker / headless CLI:

```env
LLM_MODEL=openai/<model-id-from-cloudgpu-api>
LLM_BASE_URL=https://api.cloudgpu.app/v1
LLM_API_KEY=<your-cloudgpu-api-key>
```

Replace `<model-id-from-cloudgpu-api>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`). The `openai/` prefix tells LiteLLM inside OpenHands to use the OpenAI-compatible wire protocol against `LLM_BASE_URL`.

## Option 2: Add CloudGPU MCP to OpenHands

In OpenHands `config.toml`, register CloudGPU MCP as a stdio or Streamable HTTP MCP server:

```toml
[mcp]
stdio_servers = [
  { name = "cloudgpu", command = "npx", args = ["-y", "cloudgpu-mcp"] }
]
```

Complete the browser OAuth approval when prompted (no API key needs to be pasted into chat). See [https://cloudgpu.app/docs/mcp](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4) for remote Streamable HTTP setup (`https://cloudgpu.app/mcp`).

## Option 3: Connect OpenHands to Self-Hosted vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Set `LLM_BASE_URL=http://<your-instance-host>:<port>/v1`, `LLM_MODEL=openai/<served-model-name>`, and `LLM_API_KEY=EMPTY` (if authentication is not enabled on your instance).

## Troubleshooting

- **404 on chat requests:** Make sure `LLM_BASE_URL` ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm your `LLM_API_KEY` has no extra whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
