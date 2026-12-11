# Using CloudGPU with RAGFlow

We're the CloudGPU team. This guide explains how to connect [RAGFlow](https://github.com/infiniflow/ragflow) (open-source RAG engine) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`), add [CloudGPU MCP](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4) for agent-driven GPU rental, or point RAGFlow at a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)
- MCP setup documentation: [CloudGPU MCP Docs](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect RAGFlow to CloudGPU Model API

In RAGFlow **Model Providers → Add Model → OpenAI-API-Compatible**:

- **Model Type:** `chat`
- **Model Name:** an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`)
- **Base URL:** `https://api.cloudgpu.app/v1`
- **API Key:** your `CLOUDGPU_API_KEY`
- **Max Tokens:** match the model's context window from `/api`

Then select the added model as your default **Chat Model** under **System Model Settings** or inside an individual RAGFlow Assistant / Agent.

## Option 2: Add CloudGPU MCP to RAGFlow Agents

In RAGFlow **MCP Servers → Add MCP Server**, configure the remote Streamable HTTP endpoint:

- **Name:** `cloudgpu`
- **Server Type:** `Streamable HTTP`
- **URL:** `https://cloudgpu.app/mcp`

Complete the browser OAuth approval when prompted (no API key needs to be pasted into chat). See [https://cloudgpu.app/docs/mcp](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4) for local stdio (`npx -y cloudgpu-mcp`) and client setup details.

## Option 3: Connect RAGFlow to Self-Hosted vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. In RAGFlow **Model Providers**, choose **vLLM** or **Ollama** (or **OpenAI-API-Compatible**) and set the Base URL to `http://<your-instance-host>:<port>/v1` (with `API Key: EMPTY` if authentication is not enabled on your instance).

## Troubleshooting

- **404 on chat requests:** Make sure the Base URL ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm your `CLOUDGPU_API_KEY` has no extra whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
