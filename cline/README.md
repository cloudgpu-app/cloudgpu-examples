# Using CloudGPU with Cline (VS Code)

We're the CloudGPU team. This guide explains how to connect [Cline](https://github.com/cline/cline) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`), connect [CloudGPU MCP](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4) for agent-driven GPU rental, or point Cline at a self-hosted vLLM/Ollama server on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)
- MCP setup documentation: [CloudGPU MCP Docs](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect Cline to CloudGPU Model API (OpenAI-Compatible)

1. Open the **Cline** sidebar in VS Code and click the **Settings** (gear) icon.
2. Set **API Provider** to **OpenAI Compatible**.
3. Fill in the connection fields:
   - **Base URL:** `https://api.cloudgpu.app/v1`
   - **API Key:** Your CloudGPU API key from the CloudGPU dashboard.
   - **Model ID:** Pick a current model ID from [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).
4. Click **Done** to save.

## Option 2: Add CloudGPU MCP to Cline (Rent & Manage GPUs from Chat)

You can let Cline check GPU fit, quote a rental, and manage GPU instances within spending limits you approve:

1. In Cline, open **MCP Servers -> Configure MCP Servers** (`cline_mcp_settings.json`).
2. Add the local stdio server entry:

```json
{
  "mcpServers": {
    "cloudgpu": {
      "command": "npx",
      "args": ["-y", "cloudgpu-mcp"]
    }
  }
}
```

3. Save the file and complete the browser OAuth approval when prompted (no API key needs to be pasted into chat). See [https://cloudgpu.app/docs/mcp](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4) for remote Streamable HTTP setup and optional agent rules.

## Option 3: Point Cline at Self-Hosted vLLM or Ollama on a Rented GPU

If you want dedicated GPU throughput or custom weights for coding sessions:

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. In Cline **Settings**, choose **OpenAI Compatible** and set **Base URL** to `http://<your-instance-host>:<port>/v1` (or choose **Ollama** and point to `http://<your-instance-host>:11434`).

## Troubleshooting

- **404 on chat requests:** Make sure **Base URL** ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm your CloudGPU API key has no extra whitespace and that your account has prepaid balance.
- **Model not found:** Check the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
