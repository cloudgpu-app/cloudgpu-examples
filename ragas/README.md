# Using CloudGPU with Ragas

We're the CloudGPU team. This guide explains how to configure [Ragas](https://github.com/explodinggradients/ragas) (Python RAG evaluation framework) to run evaluation metrics against CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or a self-hosted vLLM/Ollama GPU instance.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Use CloudGPU Model API as the Ragas Evaluator LLM

Install Ragas and the OpenAI Python SDK:

```sh
pip install ragas openai
```

Export your CloudGPU API key:

```sh
export CLOUDGPU_API_KEY="your-cloudgpu-api-key"
```

Pass an `AsyncOpenAI` client pointed at `https://api.cloudgpu.app/v1` into `llm_factory` (replace `<model-id>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4), such as DeepSeek, Kimi, GLM, MiniMax, or Qwen models):

```python
import asyncio
import os
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness

client = AsyncOpenAI(
    base_url="https://api.cloudgpu.app/v1",
    api_key=os.environ["CLOUDGPU_API_KEY"],
)

evaluator_llm = llm_factory("<model-id>", client=client)


async def main() -> None:
    scorer = Faithfulness(llm=evaluator_llm)
    result = await scorer.ascore(
        user_input="How is GPU rental billed on CloudGPU?",
        response="CloudGPU uses per-minute billing with a 1-minute minimum, and billing stops when the instance is destroyed.",
        retrieved_contexts=[
            "CloudGPU bills GPU instances per minute with a 1-minute minimum. Billing stops when you destroy the instance."
        ],
    )
    print("Faithfulness score:", result.value)


asyncio.run(main())
```

## Option 2: Self-Host vLLM or Ollama on a Rented GPU

For large RAG benchmark suites or private evaluation corpora where you want dedicated throughput:

1. Estimate the VRAM required for your evaluator model, quantization, context window, and concurrency with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `AsyncOpenAI` at your rented instance:
   - **vLLM:** `base_url="http://<your-instance-host>:<port>/v1"`, `api_key="EMPTY"`
   - **Ollama:** `base_url="http://<your-instance-host>:<port>/v1"`, `api_key="ollama"`
4. Destroy the GPU instance when your evaluation batch completes so billing stops immediately.

## Troubleshooting

- **Structured output / JSON parsing errors:** Some Ragas metrics require strict JSON responses. Use a stronger instruction-following model from [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4).
- **404 on chat completions:** Ensure `base_url` ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm `CLOUDGPU_API_KEY` is exported in the same shell and your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
