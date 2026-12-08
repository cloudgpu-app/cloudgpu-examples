# Using CloudGPU with n8n

We're the CloudGPU team. This guide explains how to connect [n8n](https://github.com/n8n-io/n8n) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or to a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect n8n to CloudGPU Model API (OpenAI-Compatible)

1. In n8n, open **Credentials -> Add Credential** and choose **OpenAI API**.
2. Fill in the credential fields:
   - **API Key:** Your CloudGPU API key from the CloudGPU dashboard.
   - **Base URL:** `https://api.cloudgpu.app/v1`
3. Save the credential, then add an **OpenAI Chat Model** node (or **AI Agent** with an OpenAI Chat Model sub-node) to your workflow.
4. Set **Model** to an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).

## Option 2: Connect n8n to Self-Hosted vLLM or Ollama on a Rented GPU

If your n8n workflows need dedicated GPU throughput, private weights, or batch inference:

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. In n8n:
   - For **vLLM**: create an **OpenAI API** credential with **Base URL** set to `http://<your-instance-host>:<port>/v1` (and any non-empty placeholder API key such as `EMPTY`).
   - For **Ollama**: add an **Ollama API** credential with **Base URL** set to `http://<your-instance-host>:11434`.

## Troubleshooting

- **404 on chat requests:** Make sure **Base URL** ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm your CloudGPU API key has no extra whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
