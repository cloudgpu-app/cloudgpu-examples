# Using CloudGPU with DSPy (Python)

We're the CloudGPU team. This guide explains how to connect [DSPy](https://github.com/stanfordnlp/dspy) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or to a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect DSPy to CloudGPU Model API (OpenAI-Compatible)

Install DSPy:

```bash
pip install -U dspy
```

Configure `dspy.LM` with `api_base="https://api.cloudgpu.app/v1"`:

```python
import os
import dspy

lm = dspy.LM(
    model="openai/<model-id-from-cloudgpu-api>",
    api_base="https://api.cloudgpu.app/v1",
    api_key=os.environ["CLOUDGPU_API_KEY"],
)
dspy.configure(lm=lm)

qa = dspy.ChainOfThought("question -> answer")
print(qa(question="How does KV cache scale with context length?").answer)
```

Replace `<model-id-from-cloudgpu-api>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).

## Option 2: Connect DSPy to Self-Hosted vLLM or Ollama on a Rented GPU

If you run high-volume MIPROv2/BootstrapFewShot optimization loops and want dedicated GPU throughput:

1. Estimate the VRAM required for your model, quantization, and context window with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `dspy.LM` at your vLLM or Ollama endpoint:

```python
import dspy

lm = dspy.LM(
    model="openai/<served-model-name>",
    api_base="http://<your-instance-host>:<port>/v1",
    api_key="EMPTY",
)
dspy.configure(lm=lm)
```

## Troubleshooting

- **404 on chat requests:** Make sure `api_base` ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm `CLOUDGPU_API_KEY` has no extra whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
