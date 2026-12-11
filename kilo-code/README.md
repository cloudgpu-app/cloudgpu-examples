# Using CloudGPU with Kilo Code

We're the CloudGPU team. This guide explains how to connect [Kilo Code](https://github.com/Kilo-Org/kilocode) (open-source AI coding agent for VS Code) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`), add CloudGPU MCP tools, or point Kilo Code at a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- MCP server setup: [CloudGPU MCP Docs](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect Kilo Code to CloudGPU Model API

In VS Code, open **Kilo Code → Settings → Providers**:

1. Set **API Provider** to **OpenAI Compatible**.
2. Set **Base URL** to `https://api.cloudgpu.app/v1`.
3. Set **API Key** to your CloudGPU API key.
4. Set **Model** to an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).

## Option 2: Add CloudGPU MCP in Kilo Code

In Kilo Code **MCP Servers → Edit Global MCP Settings** (`mcp_settings.json`), add the remote Streamable HTTP endpoint documented on [CloudGPU MCP Docs](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4), or run the local stdio server via `cloudgpu-mcp` with your API key stored in your environment.

## Option 3: Connect Kilo Code to Self-Hosted vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. In Kilo Code **Settings → Providers**:
   - For **vLLM**: choose **OpenAI Compatible**, set **Base URL** to `http://<your-instance-host>:<port>/v1`, and enter the served model name (`API Key: EMPTY` if authentication is not enabled on your instance).
   - For **Ollama**: choose **Ollama** and set **Base URL** to `http://<your-instance-host>:<port>`.

## Troubleshooting

- **404 on chat requests:** Make sure the OpenAI Compatible **Base URL** ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm your API key has no extra whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
