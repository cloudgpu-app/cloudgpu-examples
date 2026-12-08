# Using CloudGPU with Dify

We're the CloudGPU team. This guide explains how to connect [Dify](https://github.com/langgenius/dify) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or to a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect Dify to CloudGPU Model API (OpenAI-Compatible)

1. In Dify, open **Settings -> Model Provider**.
2. Install or locate the **OpenAI-API-compatible** provider plugin and click **Add Model**.
3. Fill in the connection fields:
   - **Model Type:** `LLM`
   - **Model Name:** Pick an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).
   - **API Key:** Your CloudGPU API key from the CloudGPU dashboard.
   - **API endpoint URL:** `https://api.cloudgpu.app/v1`
   - **Completion mode:** `Chat`
4. Click **Save**. The model is now available across Dify Chatflows, Workflows, and Agents.

## Option 2: Connect Dify to Self-Hosted vLLM or Ollama on a Rented GPU

If you need dedicated GPU throughput, private weights, or custom embeddings/rerankers for Dify workflows:

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. In Dify **Settings -> Model Provider**:
   - For **vLLM**: choose **OpenAI-API-compatible** and set **API endpoint URL** to `http://<your-instance-host>:<port>/v1`.
   - For **Ollama**: choose the **Ollama** provider and set **Base URL** to `http://<your-instance-host>:11434`.

## Troubleshooting

- **404 on chat requests:** Make sure **API endpoint URL** ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm your CloudGPU API key has no extra whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
