# Using CloudGPU with Flowise

We're the CloudGPU team. This guide explains how to connect [Flowise](https://github.com/FlowiseAI/Flowise) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or to a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect Flowise to CloudGPU Model API (OpenAI-Compatible)

1. In your Flowise Chatflow or Agentflow, add a **ChatOpenAI** (or **ChatOpenAI Custom**) node.
2. Create or select an **OpenAI API** credential and paste your CloudGPU API key from the CloudGPU dashboard.
3. Expand **Additional Parameters** on the node and set:
   - **BasePath:** `https://api.cloudgpu.app/v1`
   - **Model Name:** Pick an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).
4. Save the flow and test in the Flowise chat panel.

## Option 2: Connect Flowise to Self-Hosted vLLM or Ollama on a Rented GPU

If your Flowise pipelines need dedicated GPU throughput, custom embeddings, or private weights:

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. In Flowise:
   - For **vLLM**: use **ChatOpenAI** with **BasePath** `http://<your-instance-host>:<port>/v1` and a placeholder API key (`EMPTY`).
   - For **Ollama**: use the **ChatOllama** node with **Base URL** `http://<your-instance-host>:11434`.

## Troubleshooting

- **404 on chat requests:** Make sure **BasePath** ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm your CloudGPU API key has no extra whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
