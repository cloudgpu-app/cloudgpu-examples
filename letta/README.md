# Using CloudGPU with Letta (MemGPT)

We're the CloudGPU team. This guide explains how to connect [Letta](https://github.com/letta-ai/letta) (stateful AI agent framework with persistent memory) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`), MCP tools, or a self-hosted vLLM/Ollama GPU instance.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- MCP server documentation: [CloudGPU MCP Docs](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect Letta to CloudGPU Model API (OpenAI-Compatible)

Start the Letta server with a custom OpenAI-compatible base URL pointing to CloudGPU:

```sh
export OPENAI_API_BASE="https://api.cloudgpu.app/v1"
export OPENAI_API_KEY="your-cloudgpu-api-key"

pip install letta letta-client
letta server
```

Create a stateful agent using the Python client (replace `<model-id>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4), such as DeepSeek, Kimi, GLM, MiniMax, or Qwen models):

```python
from letta_client import Letta

client = Letta(base_url="http://localhost:8283")

agent = client.agents.create(
    name="cloudgpu-memory-agent",
    memory_blocks=[
        {"label": "human", "value": "Developer sizing GPUs for LLM inference."},
        {"label": "persona", "value": "Concise GPU infrastructure assistant."},
    ],
    llm_config={
        "model": "<model-id>",
        "model_endpoint_type": "openai",
        "model_endpoint": "https://api.cloudgpu.app/v1",
        "context_window": 32768,
    },
)

response = client.agents.messages.create(
    agent_id=agent.id,
    messages=[{"role": "user", "content": "Remember that my target GPU budget is 24 GB VRAM."}],
)
print(response.messages)
```

## Option 2: Self-Host vLLM or Ollama on a Rented GPU

For long-running stateful agents with large context windows and dedicated VRAM:

1. Estimate the VRAM required for your model, quantization, context length, and concurrency with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point Letta's `model_endpoint` at your rented instance:
   - **vLLM:** `model_endpoint_type="vllm"`, `model_endpoint="http://<your-instance-host>:<port>/v1"`
   - **Ollama:** `model_endpoint_type="ollama"`, `model_endpoint="http://<your-instance-host>:<port>"`
4. Destroy the GPU instance when your session ends so billing stops immediately.

## Optional: Attach CloudGPU MCP Tools

Letta supports connecting external MCP servers so agents can inspect GPU availability and manage instances programmatically. Follow [CloudGPU MCP Docs](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4) to register the CloudGPU MCP endpoint in your Letta MCP configuration.

## Troubleshooting

- **Tool-calling / memory-edit errors:** Letta relies on structured tool calls to update core memory blocks. Choose a model with strong tool-calling support from [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4).
- **404 on chat completions:** Ensure `model_endpoint` ends with `/v1` for OpenAI-compatible and vLLM endpoints.
- **401 / 403 errors:** Confirm `OPENAI_API_KEY` is set to your CloudGPU API key and your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
