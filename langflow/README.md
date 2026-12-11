# Using CloudGPU with Langflow

We're the CloudGPU team. This guide explains how to connect [Langflow](https://github.com/langflow-ai/langflow) (visual AI agent and RAG workflow builder) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`), add [CloudGPU MCP](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4) tools to Langflow Agents, or point Langflow at a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)
- MCP setup documentation: [CloudGPU MCP Docs](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect Langflow to CloudGPU Model API

In Langflow, drag an **OpenAI** (or **OpenAI-Compatible**) model component onto your canvas and set:

- **OpenAI API Base:** `https://api.cloudgpu.app/v1`
- **OpenAI API Key:** your `CLOUDGPU_API_KEY` (store it in Langflow Global Variables rather than hardcoding it in a flow)
- **Model Name:** an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`)

## Option 2: Add CloudGPU MCP to Langflow Agents

In Langflow, add an **MCP Tools** component and connect it to your Agent component:

- **Mode:** `Streamable HTTP` (or `SSE` if your Langflow version uses SSE transport)
- **URL:** `https://cloudgpu.app/mcp`
- Or run locally via stdio: `npx -y cloudgpu-mcp` (Node.js 18.3+)

Complete the browser OAuth approval when prompted (no API key needs to be pasted into chat). See [https://cloudgpu.app/docs/mcp](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4) for client setup details.

## Option 3: Connect Langflow to Self-Hosted vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. In Langflow, use the **OpenAI** component with `OpenAI API Base: http://<your-instance-host>:<port>/v1` (or the **Ollama** component with your instance URL) and set `API Key: EMPTY` if authentication is not enabled on your instance.

## Troubleshooting

- **404 on chat requests:** Make sure the API Base URL ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm your `CLOUDGPU_API_KEY` has no extra whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
