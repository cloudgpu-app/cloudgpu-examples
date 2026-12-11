# Using CloudGPU with DeepEval

We're the CloudGPU team. This guide explains how to configure [DeepEval](https://github.com/confident-ai/deepeval) (LLM evaluation and unit-testing framework) to run LLM-as-a-Judge metrics against CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or a self-hosted vLLM/Ollama GPU instance.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Use CloudGPU Model API as a DeepEval Judge

Install DeepEval and the OpenAI Python SDK:

```sh
pip install deepeval openai
```

Export your CloudGPU API key:

```sh
export CLOUDGPU_API_KEY="your-cloudgpu-api-key"
```

Create a custom `DeepEvalBaseLLM` wrapper pointing to `https://api.cloudgpu.app/v1` (replace `<model-id>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4), such as DeepSeek, Kimi, GLM, MiniMax, or Qwen models):

```python
import os
from openai import OpenAI, AsyncOpenAI
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase


class CloudGPUJudge(DeepEvalBaseLLM):
    def __init__(self, model_name: str, base_url: str = "https://api.cloudgpu.app/v1", api_key: str | None = None):
        self.model_name = model_name
        self.base_url = base_url
        self.api_key = api_key or os.environ["CLOUDGPU_API_KEY"]
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        self.async_client = AsyncOpenAI(base_url=self.base_url, api_key=self.api_key)

    def load_model(self):
        return self.client

    def generate(self, prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return resp.choices[0].message.content or ""

    async def a_generate(self, prompt: str) -> str:
        resp = await self.async_client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return resp.choices[0].message.content or ""

    def get_model_name(self) -> str:
        return self.model_name


judge = CloudGPUJudge(model_name="<model-id>")
metric = AnswerRelevancyMetric(threshold=0.7, model=judge)
test_case = LLMTestCase(
    input="How does FP8 KV cache affect LLM inference VRAM?",
    actual_output="FP8 KV cache halves KV cache memory compared to FP16, allowing longer context lengths or higher concurrency on the same GPU.",
)
metric.measure(test_case)
print(metric.score, metric.reason)
```

## Option 2: Self-Host vLLM or Ollama on a Rented GPU

For large-scale evaluation suites or private datasets where you want a dedicated judge model:

1. Estimate the VRAM required for your model, quantization, context window, and concurrency with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `CloudGPUJudge` (or DeepEval's local model CLI `deepeval set-local-model`) at your rented instance:
   - **vLLM:** `http://<your-instance-host>:<port>/v1` (`api_key="EMPTY"`)
   - **Ollama:** `http://<your-instance-host>:<port>/v1` (`api_key="ollama"`)
4. Destroy the GPU instance when your evaluation run finishes so billing stops immediately.

## Troubleshooting

- **JSON parsing errors in judge metrics:** Some evaluation metrics expect strict JSON output. Use a stronger reasoning/instruction model from [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or set `temperature=0`.
- **404 on chat completions:** Ensure `base_url` ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm `CLOUDGPU_API_KEY` is exported in the same shell and your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
