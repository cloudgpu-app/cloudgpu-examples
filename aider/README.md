# Using CloudGPU with Aider (Terminal AI Pair Programming)

We're the CloudGPU team. This guide explains how to run [Aider](https://github.com/Aider-AI/aider) with CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or with a self-hosted vLLM/Ollama server on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Run Aider with CloudGPU Model API (OpenAI-Compatible)

Export your CloudGPU API base URL and key, then pass the model ID prefixed with `openai/`:

```bash
export OPENAI_API_BASE="https://api.cloudgpu.app/v1"
export OPENAI_API_KEY="your_cloudgpu_api_key"

aider --model openai/<model-id-from-cloudgpu-api>
```

- Pick an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).
- Or save these settings in `.aider.conf.yml` in your repo root:

```yaml
openai-api-base: https://api.cloudgpu.app/v1
model: openai/<model-id-from-cloudgpu-api>
```

## Option 2: Run Aider Against Self-Hosted vLLM or Ollama on a Rented GPU

If you want dedicated GPU throughput or custom fine-tuned weights for large-repo edits:

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Start Aider against your instance:

```bash
# vLLM (OpenAI-compatible)
export OPENAI_API_BASE="http://<your-instance-host>:<port>/v1"
export OPENAI_API_KEY="EMPTY"
aider --model openai/<served-model-name>

# Ollama
export OLLAMA_API_BASE="http://<your-instance-host>:11434"
aider --model ollama_chat/<model-tag>
```

## Troubleshooting

- **404 on chat requests:** Make sure `OPENAI_API_BASE` ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm `OPENAI_API_KEY` has no extra whitespace and that your CloudGPU account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
