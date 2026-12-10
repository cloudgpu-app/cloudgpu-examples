# Using CloudGPU with AnythingLLM

We're the CloudGPU team. This guide explains how to connect [AnythingLLM](https://github.com/Mintplex-Labs/anything-llm) (Desktop or Docker) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or to a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect AnythingLLM to CloudGPU Model API (Generic OpenAI)

1. Open **Settings -> AI Providers -> LLM** in AnythingLLM.
2. Select **Generic OpenAI** as the LLM Provider.
3. Fill in the connection fields:
   - **Base URL:** `https://api.cloudgpu.app/v1`
   - **API Key:** Your CloudGPU API key from the CloudGPU dashboard.
   - **Chat Model Name:** Pick an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).
   - **Token context window:** Match your chosen model's context length.
4. Click **Save changes**.

## Option 2: Connect AnythingLLM to Self-Hosted vLLM or Ollama on a Rented GPU

If you want dedicated GPU throughput for large-document RAG or private weights:

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. In AnythingLLM **Settings -> AI Providers -> LLM**:
   - For **vLLM**: choose **Generic OpenAI** with **Base URL** `http://<your-instance-host>:<port>/v1` and API Key `EMPTY`.
   - For **Ollama**: choose **Ollama** and set **Ollama Base URL** to `http://<your-instance-host>:11434`.

## Troubleshooting

- **404 on chat requests:** Make sure **Base URL** ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm your CloudGPU API key has no extra whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
