# Using CloudGPU with MetaGPT

We're the CloudGPU team. This guide explains how to configure [MetaGPT](https://github.com/FoundationAgents/MetaGPT) (Python multi-agent software development framework) to call CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or a self-hosted vLLM/Ollama GPU instance.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Use CloudGPU Model API with MetaGPT

Install MetaGPT and initialize its configuration file:

```sh
pip install --upgrade metagpt
metagpt --init-config
```

Edit `~/.metagpt/config2.yaml` to use CloudGPU's OpenAI-compatible endpoint (replace `<model-id>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4), such as DeepSeek, Kimi, GLM, MiniMax, or Qwen models):

```yaml
llm:
  api_type: "openai"
  model: "<model-id>"
  base_url: "https://api.cloudgpu.app/v1"
  api_key: "your-cloudgpu-api-key"
```

Run a MetaGPT software generation task:

```sh
metagpt "Create a CLI tool in Python that converts CSV files to JSON"
```

## Option 2: Self-Host vLLM or Ollama on a Rented GPU

For dedicated throughput, private codebases, or custom fine-tuned weights:

1. Estimate the VRAM required for your model, quantization, context window, and concurrency with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Update `~/.metagpt/config2.yaml` to point at your rented instance:
   - **vLLM:** `api_type: "openai"`, `base_url: "http://<your-instance-host>:<port>/v1"`, `api_key: "EMPTY"`
   - **Ollama (OpenAI-compatible):** `api_type: "openai"`, `base_url: "http://<your-instance-host>:<port>/v1"`, `api_key: "ollama"`
4. Destroy the GPU instance when your multi-agent run finishes so billing stops immediately.

## Troubleshooting

- **401 / 403 errors:** Confirm `api_key` in `~/.metagpt/config2.yaml` matches your CloudGPU API key and your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
- **Long multi-agent runs:** Set `max_token` or `timeout` in `~/.metagpt/config2.yaml` if a role generates long design docs or code files.
