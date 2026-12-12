# Use Skyvern with CloudGPU's OpenAI-Compatible API

Connect [Skyvern](https://github.com/Skyvern-AI/skyvern) (open-source browser automation agent) to [CloudGPU's OpenAI-compatible model API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) for DeepSeek, Kimi, GLM, MiniMax, and more.

## Prerequisites

- A CloudGPU API key from your [CloudGPU dashboard](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Live model IDs from the [model catalog](https://cloudgpu.app/v1/models) and current rates on [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- Skyvern installed (`pip install skyvern` or Docker Compose per the Skyvern docs)

## 1. Configure Environment Variables

Skyvern uses LiteLLM under the hood, so you can point `OPENAI_COMPATIBLE` at CloudGPU's `/v1` base URL:

```bash
export ENABLE_OPENAI_COMPATIBLE=true
export OPENAI_COMPATIBLE_API_KEY="YOUR_CLOUDGPU_API_KEY"
export OPENAI_COMPATIBLE_API_BASE="https://cloudgpu.app/v1"
export OPENAI_COMPATIBLE_MODEL_NAME="deepseek-chat"
export LLM_KEY="OPENAI_COMPATIBLE"
```

Replace `deepseek-chat` with any active model ID listed at `https://cloudgpu.app/v1/models`.

## 2. Verify Connectivity Before Running a Workflow

```bash
curl -sS https://cloudgpu.app/v1/chat/completions \
  -H "Authorization: Bearer $OPENAI_COMPATIBLE_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-chat",
    "messages": [{"role": "user", "content": "Reply with OK."}],
    "max_tokens": 16
  }'
```

## 3. Run Skyvern

Start Skyvern as usual (`skyvern run all` or `docker compose up`) and submit a task through the Skyvern UI or Python SDK:

```python
from skyvern import Skyvern

skyvern = Skyvern()
task = skyvern.run_task(
    prompt="Navigate to https://cloudgpu.app/v1/models and extract the first 5 model IDs."
)
print(task)
```

## Notes

- Check [Agent API documentation](https://cloudgpu.app/docs/agents?utm_source=github&utm_medium=github&utm_campaign=v4) if you also want your agent to discover or rent on-demand GPUs via API or MCP.
- If you need dedicated GPU compute for self-hosting a vision-language model behind Skyvern, check VRAM requirements first on the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) and review [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, stops when destroyed).
