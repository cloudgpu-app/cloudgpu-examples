# Using CloudGPU with Pipecat (Python)

We're the CloudGPU team. This guide shows how to connect [Pipecat](https://github.com/pipecat-ai/pipecat) real-time voice and multimodal AI pipelines to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or to a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect Pipecat to CloudGPU Model API (OpenAI-Compatible)

Install `pipecat-ai` with the OpenAI service extra:

```bash
pip install -U "pipecat-ai[openai]"
```

Set `CLOUDGPU_API_KEY` and configure `OpenAILLMService` with `base_url="https://api.cloudgpu.app/v1"`:

```python
import os
from pipecat.services.openai.llm import OpenAILLMService

llm = OpenAILLMService(
    api_key=os.environ["CLOUDGPU_API_KEY"],
    base_url="https://api.cloudgpu.app/v1",
    model="<model-id-from-cloudgpu-api>",
)
```

Replace `<model-id-from-cloudgpu-api>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).

## Option 2: Connect Pipecat to Self-Hosted vLLM or Ollama on a Rented GPU

If you need dedicated throughput, custom quantization, or predictable latency for real-time voice pipelines:

1. Check required VRAM for your target model, quantization, context length, and concurrency with the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Deploy a [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) on an available GPU (check live inventory at [/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4); billing is per minute, 1-minute minimum, and stops when destroyed — see [/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `OpenAILLMService` at your instance's OpenAI-compatible endpoint:

```python
from pipecat.services.openai.llm import OpenAILLMService

llm = OpenAILLMService(
    api_key="EMPTY",
    base_url="http://<your-gpu-host>:8000/v1",
    model="Qwen/Qwen3-32B",
)
```

## Notes

- Check live GPU availability on [/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4) and current per-minute GPU / token rates on [/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4).
- Billing is per minute (1-minute minimum) and stops when you destroy the instance.
