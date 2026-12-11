# Using CloudGPU with LightRAG

We're the CloudGPU team. This guide explains how to configure [LightRAG](https://github.com/HKUDS/LightRAG) (graph-enhanced retrieval-augmented generation framework) to run entity extraction, indexing, and queries against CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or a self-hosted vLLM/Ollama GPU instance.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Use CloudGPU Model API with LightRAG

Install LightRAG:

```sh
pip install lightrag-hku
```

Export your CloudGPU API key:

```sh
export CLOUDGPU_API_KEY="your-cloudgpu-api-key"
```

Pass `openai_complete_if_cache` pointed at `https://api.cloudgpu.app/v1` as your `llm_model_func` (replace `<model-id>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4), such as DeepSeek, Kimi, GLM, MiniMax, or Qwen models):

```python
import asyncio
import os
from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import openai_complete_if_cache
from lightrag.utils import EmbeddingFunc

WORKING_DIR = "./lightrag_storage"
os.makedirs(WORKING_DIR, exist_ok=True)


async def cloudgpu_llm(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list | None = None,
    **kwargs,
) -> str:
    return await openai_complete_if_cache(
        model="<model-id>",
        prompt=prompt,
        system_prompt=system_prompt,
        history_messages=history_messages or [],
        api_key=os.environ["CLOUDGPU_API_KEY"],
        base_url="https://api.cloudgpu.app/v1",
        **kwargs,
    )


async def main() -> None:
    # Pair with your preferred local or hosted embedding function
    rag = LightRAG(
        working_dir=WORKING_DIR,
        llm_model_func=cloudgpu_llm,
    )
    await rag.initialize_storages()

    await rag.ainsert(
        "CloudGPU bills GPU instances per minute with a 1-minute minimum. "
        "Billing stops when the instance is destroyed."
    )

    answer = await rag.aquery(
        "How does CloudGPU bill rented GPUs?",
        param=QueryParam(mode="hybrid"),
    )
    print(answer)


asyncio.run(main())
```

## Option 2: Self-Host vLLM or Ollama on a Rented GPU

LightRAG performs heavy parallel entity-extraction calls during initial graph indexing. For large document corpora or private knowledge bases:

1. Estimate the VRAM required for your extraction model, quantization, context window, and concurrency with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `base_url` in `openai_complete_if_cache` at your rented instance:
   - **vLLM:** `base_url="http://<your-instance-host>:<port>/v1"`, `api_key="EMPTY"`
   - **Ollama:** `base_url="http://<your-instance-host>:<port>/v1"`, `api_key="ollama"`
4. Destroy the GPU instance after graph indexing completes so billing stops immediately.

## Troubleshooting

- **Rate limits or slow graph indexing:** Lower `llm_model_max_async` in `LightRAG(...)` or move bulk indexing to a dedicated vLLM GPU instance.
- **404 on chat completions:** Ensure `base_url` ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm `CLOUDGPU_API_KEY` is exported in the same shell and your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
