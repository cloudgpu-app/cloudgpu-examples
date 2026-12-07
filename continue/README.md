# Using CloudGPU with Continue (VS Code & JetBrains)

We're the CloudGPU team. This guide explains how to connect [Continue](https://github.com/continuedev/continue) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`), add [CloudGPU MCP](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4) for agent-driven GPU rental, or point Continue at a self-hosted vLLM or Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)
- MCP setup documentation: [CloudGPU MCP Docs](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect Continue to CloudGPU Model API (OpenAI-Compatible)

Open your Continue configuration file (`~/.continue/config.yaml`) and add an OpenAI-compatible model entry:

```yaml
name: CloudGPU Config
version: 1.0.0
schema: v1
models:
  - name: CloudGPU Chat
    provider: openai
    model: <model-id-from-cloudgpu-api>
    apiBase: https://api.cloudgpu.app/v1
    apiKey: ${CLOUDGPU_API_KEY}
    roles:
      - chat
      - edit
      - apply
```

- Replace `<model-id-from-cloudgpu-api>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).
- Set `CLOUDGPU_API_KEY` in your environment (or paste your key directly if you prefer local config).

## Option 2: Add CloudGPU MCP to Continue (Rent & Manage GPUs from Chat)

In `~/.continue/config.yaml`, add `mcpServers`:

```yaml
mcpServers:
  - name: cloudgpu
    command: npx
    args:
      - -y
      - cloudgpu-mcp
```

Reload Continue and complete the browser OAuth approval when prompted (no API key needs to be pasted into chat). See [https://cloudgpu.app/docs/mcp](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4) for remote Streamable HTTP setup and optional agent rules.

## Option 3: Point Continue at Self-Hosted vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `apiBase` in `~/.continue/config.yaml` to `http://<your-instance-host>:<port>/v1` (or use `provider: ollama` with `apiBase: http://<your-instance-host>:11434`).

## Troubleshooting

- **404 on chat requests:** Make sure `apiBase` ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm your CloudGPU API key has no extra whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
