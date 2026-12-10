# Using CloudGPU with Mastra (TypeScript)

We're the CloudGPU team. This guide explains how to connect [Mastra](https://github.com/mastra-ai/mastra) agents to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or to a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect Mastra to CloudGPU Model API (OpenAI-Compatible)

Install `@ai-sdk/openai-compatible`:

```bash
npm install @mastra/core @ai-sdk/openai-compatible
```

Create an OpenAI-compatible provider pointed at `https://api.cloudgpu.app/v1`:

```ts
import { Agent } from "@mastra/core/agent";
import { createOpenAICompatible } from "@ai-sdk/openai-compatible";

const cloudgpu = createOpenAICompatible({
  name: "cloudgpu",
  baseURL: "https://api.cloudgpu.app/v1",
  apiKey: process.env.CLOUDGPU_API_KEY,
});

export const assistant = new Agent({
  name: "CloudGPU Assistant",
  instructions: "You are a concise technical assistant.",
  model: cloudgpu("<model-id-from-cloudgpu-api>"),
});
```

Replace `<model-id-from-cloudgpu-api>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).

## Option 2: Connect Mastra to Self-Hosted vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Set `baseURL: "http://<your-instance-host>:<port>/v1"` and `apiKey: "EMPTY"` in `createOpenAICompatible(...)`.

## Troubleshooting

- **404 on chat requests:** Make sure `baseURL` ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm `CLOUDGPU_API_KEY` has no extra whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
