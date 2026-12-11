# Using CloudGPU with bolt.diy

We're the CloudGPU team. This guide explains how to connect [bolt.diy](https://github.com/stackblitz-labs/bolt.diy) (open-source AI full-stack web development agent) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or point bolt.diy at a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect bolt.diy to CloudGPU Model API

In bolt.diy **Settings → Providers → OpenAILike** (or via `.env.local` in your bolt.diy project):

```env
OPENAI_LIKE_API_BASE_URL=https://api.cloudgpu.app/v1
OPENAI_LIKE_API_KEY=your_cloudgpu_api_key
```

Then in the bolt.diy model selector, choose **OpenAILike** and enter an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).

## Option 2: Connect bolt.diy to Self-Hosted vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. In bolt.diy **Settings → Providers**, set:
   - For **vLLM** (`OpenAILike`): `OPENAI_LIKE_API_BASE_URL=http://<your-instance-host>:<port>/v1` (with `API Key: EMPTY` if authentication is not enabled on your instance).
   - For **Ollama**: `OLLAMA_API_BASE_URL=http://<your-instance-host>:<port>`.

## Troubleshooting

- **404 on chat requests:** Make sure `OPENAI_LIKE_API_BASE_URL` ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm your `CLOUDGPU_API_KEY` has no extra whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
