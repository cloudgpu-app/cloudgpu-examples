# Using CloudGPU with LiveKit Agents (Python)

We're the CloudGPU team. This guide shows how to connect [LiveKit Agents](https://github.com/livekit/agents) real-time voice and multimodal AI agents to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or to a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect LiveKit Agents to CloudGPU Model API (OpenAI-Compatible)

Install `livekit-agents` with the OpenAI plugin:

```bash
pip install -U "livekit-agents[openai]"
```

Set `CLOUDGPU_API_KEY` and configure `openai.LLM` with `base_url="https://api.cloudgpu.app/v1"`:

```python
import os
from livekit.agents import Agent, AgentSession, JobContext, WorkerOptions, cli
from livekit.plugins import openai


async def entrypoint(ctx: JobContext):
    await ctx.connect()

    session = AgentSession(
        llm=openai.LLM(
            model="<model-id-from-cloudgpu-api>",
            api_key=os.environ["CLOUDGPU_API_KEY"],
            base_url="https://api.cloudgpu.app/v1",
        ),
    )

    await session.start(
        room=ctx.room,
        agent=Agent(instructions="Be concise and factual."),
    )


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
```

Replace `<model-id-from-cloudgpu-api>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).

## Option 2: Connect LiveKit Agents to Self-Hosted vLLM or Ollama on a Rented GPU

If you need dedicated throughput, custom quantization, or low-jitter voice turn-taking on a single model:

1. Check required VRAM for your target model, quantization, context length, and concurrency with the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Deploy a [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) on an available GPU (check live inventory at [/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4); billing is per minute, 1-minute minimum, and stops when destroyed — see [/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `openai.LLM` at your instance's OpenAI-compatible endpoint:

```python
from livekit.plugins import openai

llm = openai.LLM(
    model="Qwen/Qwen3-32B",
    api_key="EMPTY",  # or your vLLM --api-key
    base_url="https://<your-gpu-host>:8000/v1",  # or :11434/v1 for Ollama
)
```

## Notes

- Keep `CLOUDGPU_API_KEY` in environment variables or a secret manager; never hardcode keys in source files.
- Remember to destroy rented GPU instances when finished so per-minute billing stops.
