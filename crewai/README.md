# CrewAI + CloudGPU

Run [CrewAI](https://github.com/crewAIInc/crewAI) multi-agent workflows with [CloudGPU's OpenAI-compatible Model API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or a self-hosted vLLM / Ollama instance rented on [CloudGPU](https://cloudgpu.app/rent-gpu?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, stops when destroyed).

> Disclosure: We're the CloudGPU team.

## Prerequisites

```bash
pip install crewai
```

## Option 1: CloudGPU Model API (OpenAI-compatible)

Set your API key from the CloudGPU dashboard and point CrewAI's `LLM` at CloudGPU's OpenAI-compatible endpoint:

```bash
export CLOUDGPU_API_KEY="your-cloudgpu-api-key"
```

```python
import os
from crewai import Agent, Task, Crew, LLM

llm = LLM(
    model="openai/deepseek-v3",
    base_url="https://api.cloudgpu.app/v1",
    api_key=os.environ["CLOUDGPU_API_KEY"],
    temperature=0.2,
)

researcher = Agent(
    role="GPU Sizing Researcher",
    goal="Estimate VRAM requirements and GPU fit for LLM serving workloads",
    backstory="You calculate model weight, KV cache, and overhead budgets.",
    llm=llm,
)

writer = Agent(
    role="Deployment Engineer",
    goal="Turn sizing notes into a concise vLLM launch command",
    backstory="You write reproducible serving configs for production teams.",
    llm=llm,
)

sizing_task = Task(
    description="Estimate VRAM needed for Llama 3.3 70B at 4-bit quantization with 8k context.",
    expected_output="Weight memory, KV cache estimate, and recommended GPU class.",
    agent=researcher,
)

config_task = Task(
    description="Write a vLLM launch command matching the sizing output.",
    expected_output="A single reproducible shell command with key memory flags explained.",
    agent=writer,
)

crew = Crew(agents=[researcher, writer], tasks=[sizing_task, config_task], verbose=True)
print(crew.kickoff())
```

For current API model availability and rates, see [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4).

## Option 2: Self-hosted vLLM or Ollama on a rented GPU

If your CrewAI agents need dedicated throughput, custom quantizations, or high concurrency, rent a GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (check live GPU availability at [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).

Before picking a GPU, estimate total VRAM (weights + KV cache + runtime overhead) with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).

### Point CrewAI at your self-hosted vLLM endpoint

```python
from crewai import LLM

llm = LLM(
    model="openai/Qwen/Qwen3-32B",
    base_url="http://<your-instance-host>:<port>/v1",
    api_key="EMPTY",
)
```

### Point CrewAI at your self-hosted Ollama endpoint

```python
from crewai import LLM

llm = LLM(
    model="ollama/qwen3:32b",
    base_url="http://<your-instance-host>:11434",
)
```

## Links

- [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)
- [CloudGPU Model API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- [vLLM Template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4)
- [Ollama Template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4)
- [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- [Live GPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)
