# Using CloudGPU with Cherry Studio

We're the CloudGPU team. This guide explains how to connect [Cherry Studio](https://github.com/CherryHQ/cherry-studio) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`), configure [CloudGPU MCP](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4) for agent-driven GPU rental, or connect Cherry Studio to a self-hosted vLLM/Ollama server on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)
- MCP setup documentation: [CloudGPU MCP Docs](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect Cherry Studio to CloudGPU Model API (OpenAI-Compatible)

1. Open **Settings -> Model Provider** in Cherry Studio and click **+ Add** to create a custom provider (Type: **OpenAI**).
2. Fill in the connection fields:
   - **API Key:** Your CloudGPU API key from the CloudGPU dashboard.
   - **API Host:** `https://api.cloudgpu.app/v1`
3. Click **Manage** (or **+ Add**) under Models and add an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).
4. Click **Check** to verify connectivity.

## Option 2: Add CloudGPU MCP to Cherry Studio

1. Open **Settings -> MCP Servers** in Cherry Studio and click **Add Server**.
2. Choose **STDIO** and set:
   - **Command:** `npx`
   - **Arguments:** `-y cloudgpu-mcp`
3. Enable the server and complete the browser OAuth approval when prompted (no API key needs to be pasted into chat). See [https://cloudgpu.app/docs/mcp](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4) for remote Streamable HTTP setup.

## Option 3: Connect Cherry Studio to Self-Hosted vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point **API Host** to `http://<your-instance-host>:<port>/v1` (or use the built-in **Ollama** provider with `http://<your-instance-host>:11434`).

## Troubleshooting

- **404 on chat requests:** Make sure **API Host** ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm your CloudGPU API key has no extra whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
