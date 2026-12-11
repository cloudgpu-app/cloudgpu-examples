# Using CloudGPU with Crawl4AI

We're the CloudGPU team. This guide explains how to connect [Crawl4AI](https://github.com/unclecode/crawl4ai) (open-source LLM-friendly web crawler and structured data extractor) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or to a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Use CloudGPU Model API

Install Crawl4AI and Playwright browser dependencies:

```sh
pip install crawl4ai pydantic
crawl4ai-setup
```

Export your API key:

```sh
export CLOUDGPU_API_KEY="your-cloudgpu-api-key"
```

Configure `LLMConfig` with `provider="openai/<model-id>"` and `base_url="https://api.cloudgpu.app/v1"` (replace `<model-id>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4), such as DeepSeek, Kimi, GLM, MiniMax, or Qwen models):

```python
import asyncio
import os
from pydantic import BaseModel
from crawl4ai import AsyncWebCrawler, CrawlerRunConfig, LLMConfig
from crawl4ai.extraction_strategy import LLMExtractionStrategy


class PageSummary(BaseModel):
    title: str
    key_points: list[str]


async def main() -> None:
    llm_config = LLMConfig(
        provider="openai/<model-id>",
        api_token=os.environ["CLOUDGPU_API_KEY"],
        base_url="https://api.cloudgpu.app/v1",
    )

    strategy = LLMExtractionStrategy(
        llm_config=llm_config,
        schema=PageSummary.model_json_schema(),
        extraction_type="schema",
        instruction="Extract the page title and up to 3 concise key points.",
    )

    run_config = CrawlerRunConfig(extraction_strategy=strategy)

    async with AsyncWebCrawler() as crawler:
        result = await crawler.arun(
            url="https://cloudgpu.app/gpu-vram-calculator",
            config=run_config,
        )
        print(result.extracted_content)


if __name__ == "__main__":
    asyncio.run(main())
```

## Option 2: Self-Host vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your extraction model, quantization, context length, and concurrency with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `LLMConfig` at your rented instance:
   - **vLLM:**
     ```python
     llm_config = LLMConfig(
         provider="openai/<served-model-name>",
         api_token="EMPTY",
         base_url="http://<your-instance-host>:<port>/v1",
     )
     ```
   - **Ollama:**
     ```python
     llm_config = LLMConfig(
         provider="ollama/<model-tag>",
         base_url="http://<your-instance-host>:<port>",
     )
     ```
4. Destroy the GPU instance when your crawl finishes so billing stops immediately.

## Troubleshooting

- **404 on extraction requests:** Make sure `base_url` for OpenAI-compatible endpoints ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm `CLOUDGPU_API_KEY` is exported in the same shell and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
