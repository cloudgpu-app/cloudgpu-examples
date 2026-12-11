# Using CloudGPU with Inspect AI (Python)

We're the CloudGPU team. This guide shows how to run [Inspect AI](https://github.com/UKGovernmentBEIS/inspect_ai) LLM and agent evaluations against CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Evaluate Models via CloudGPU Model API (OpenAI-Compatible)

Install `inspect-ai` and `openai`:

```bash
pip install -U inspect-ai openai
```

Set `CLOUDGPU_API_KEY` and point Inspect AI's `openai-api` provider at `https://api.cloudgpu.app/v1`:

```bash
export CLOUDGPU_API_KEY="your-cloudgpu-api-key"

inspect eval eval_task.py \
  --model openai-api/cloudgpu/<model-id-from-cloudgpu-api> \
  -M base_url=https://api.cloudgpu.app/v1 \
  -M api_key="$CLOUDGPU_API_KEY"
```

Example minimal `eval_task.py`:

```python
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import match
from inspect_ai.solver import generate


@task
def arithmetic_check():
    return Task(
        dataset=[
            Sample(input="What is 17 * 23? Reply with the number only.", target="391"),
        ],
        solver=[generate()],
        scorer=match(numeric=True),
    )
```

Replace `<model-id-from-cloudgpu-api>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).

## Option 2: Evaluate Self-Hosted vLLM or Ollama on a Rented GPU

When evaluating custom fine-tunes, quantized checkpoints, or high-concurrency agent benchmarks on dedicated hardware:

1. Estimate required VRAM for your model, quantization, context length, and concurrency with the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) (see also [LLM inference GPU rental](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=github&utm_medium=github&utm_campaign=v4)).
2. Deploy a [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) on an available GPU (check live inventory at [/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4); billing is per minute, 1-minute minimum, and stops when destroyed — see [/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Run `inspect eval` against your instance's OpenAI-compatible endpoint:

```bash
inspect eval eval_task.py \
  --model openai-api/vllm/Qwen/Qwen3-32B \
  -M base_url=https://<your-gpu-host>:8000/v1 \
  -M api_key=EMPTY
```

## Notes

- Keep `CLOUDGPU_API_KEY` in environment variables or a secret manager; never hardcode keys in source files.
- Remember to destroy rented GPU instances after evaluations finish so per-minute billing stops.
