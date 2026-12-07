# Using CloudGPU with Roo Code (VS Code)

We're the CloudGPU team. This guide shows how to connect [Roo Code](https://github.com/RooCodeInc/Roo-Code) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`), add [CloudGPU MCP](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4) for agent-driven GPU rental, or point Roo Code at a self-hosted vLLM or Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)
- MCP setup documentation: [CloudGPU MCP Docs](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect Roo Code to CloudGPU Model API (OpenAI-Compatible)

1. Open the **Roo Code** sidebar in VS Code and click the **Settings** (gear) icon.
2. Under **Providers**, create or select a profile and set **API Provider** to **OpenAI Compatible**.
3. Fill in the connection fields:
   - **Base URL:** `https://api.cloudgpu.app/v1`
   - **API Key:** Your CloudGPU API key from the CloudGPU dashboard.
   - **Model:** Pick a current model ID from [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).
4. Click **Save** to apply the profile. You can assign different profiles per Roo Code mode (Architect, Code, Debug, Ask).

## Option 2: Add CloudGPU MCP to Roo Code (Rent & Manage GPUs from Chat)

You can let Roo Code check GPU fit, quote a rental, and manage GPU instances within spending limits you approve:

1. In Roo Code, open the **MCP Servers** panel and click **Edit Global MCP** (or **Edit Project MCP** for `.roo/mcp.json`).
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

## Option 3: Point Roo Code at Self-Hosted vLLM or Ollama on a Rented GPU

If you want dedicated GPU throughput or custom weights for coding workflows:

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. In Roo Code **Settings**, choose **OpenAI Compatible** and set **Base URL** to `http://<your-instance-host>:<port>/v1` (or choose **Ollama** and set **Base URL** to `http://<your-instance-host>:11434`).

## Troubleshooting

- **404 on chat requests:** Make sure **Base URL** ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm your CloudGPU API key has no extra whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
