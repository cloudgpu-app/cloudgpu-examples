# Using CloudGPU with Goose (AI Coding Agent)

We're the CloudGPU team. This guide explains how to connect [Goose](https://github.com/block/goose) (CLI & Desktop) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`), add [CloudGPU MCP](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4) as a Goose extension for agent-driven GPU rental, or point Goose at a self-hosted vLLM/Ollama server on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)
- MCP setup documentation: [CloudGPU MCP Docs](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect Goose to CloudGPU Model API (OpenAI-Compatible)

Run `goose configure` and select **Configure Providers -> OpenAI** (or set environment variables):

```bash
export OPENAI_HOST="https://api.cloudgpu.app"
export OPENAI_BASE_PATH="v1/chat/completions"
export OPENAI_API_KEY="your_cloudgpu_api_key"
export GOOSE_MODEL="<model-id-from-cloudgpu-api>"

goose session
```

Replace `<model-id-from-cloudgpu-api>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).

## Option 2: Add CloudGPU MCP as a Goose Extension

1. Run `goose configure` -> **Add Extension -> Command-line Extension**.
2. Set:
   - **Name:** `cloudgpu`
   - **Command:** `npx -y cloudgpu-mcp`
3. Complete the browser OAuth approval when prompted (no API key needs to be pasted into chat). See [https://cloudgpu.app/docs/mcp](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4) for remote Streamable HTTP setup.

## Option 3: Point Goose at Self-Hosted vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `OPENAI_HOST` to `http://<your-instance-host>:<port>` with `OPENAI_API_KEY="EMPTY"` (or select the **Ollama** provider in `goose configure` and set `OLLAMA_HOST=http://<your-instance-host>:11434`).

## Troubleshooting

- **404 on chat requests:** Verify `OPENAI_HOST` and `OPENAI_BASE_PATH` resolve to `/v1/chat/completions`.
- **401 / 403 errors:** Confirm `OPENAI_API_KEY` has no extra whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
