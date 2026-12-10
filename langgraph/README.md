# Using CloudGPU with LangGraph (Python)

We're the CloudGPU team. This guide shows how to run [LangGraph](https://github.com/langchain-ai/langgraph) stateful agent workflows against CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect LangGraph to CloudGPU Model API (OpenAI-Compatible)

Install `langgraph` and `langchain-openai`:

```bash
pip install -U langgraph langchain-openai
```

Set `CLOUDGPU_API_KEY` and point `ChatOpenAI` at `https://api.cloudgpu.app/v1`:

```python
import os
from typing import Annotated, TypedDict
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages


class State(TypedDict):
    messages: Annotated[list, add_messages]


llm = ChatOpenAI(
    model="<model-id-from-cloudgpu-api>",
    api_key=os.environ["CLOUDGPU_API_KEY"],
    base_url="https://api.cloudgpu.app/v1",
)


def assistant(state: State) -> State:
    return {"messages": [llm.invoke(state["messages"])]}


graph = (
    StateGraph(State)
    .add_node("assistant", assistant)
    .add_edge(START, "assistant")
    .add_edge("assistant", END)
    .compile()
)

result = graph.invoke(
    {"messages": [("user", "Explain how KV cache scales with context length in two sentences.")]}
)
print(result["messages"][-1].content)
```

Replace `<model-id-from-cloudgpu-api>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).

## Option 2: Connect LangGraph to Self-Hosted vLLM or Ollama on a Rented GPU

1. Estimate the VRAM required for your model weights, quantization, context length, and concurrent graph branches with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `ChatOpenAI` at your vLLM or Ollama OpenAI-compatible endpoint:

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="<served-model-name>",
    api_key="EMPTY",
    base_url="http://<your-instance-host>:<port>/v1",
)
```

## Troubleshooting

- **404 on chat requests:** Ensure `base_url` ends with `/v1` (not `/v1/chat/completions`).
- **401 / 403 errors:** Confirm `CLOUDGPU_API_KEY` has no trailing whitespace and that your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
- **OOM with parallel LangGraph branches:** Fan-out nodes (`Send` / parallel branches) multiply active KV cache allocations; cap `max_concurrency` in `graph.invoke(..., config={"max_concurrency": 2})` or lower `--max-num-seqs` / context length on your vLLM instance.
