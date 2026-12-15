# Ollama Structured JSON Schema Outputs on a Rented Cloud GPU

Enforce strict JSON Schema outputs from Ollama on a rented GPU using both Ollama's native `/api/chat` (`format`) and the OpenAI-compatible `response_format` endpoint, plus a two-step pattern when combining tool calls with structured final answers.

*We're the CloudGPU team. This guide works on any Linux GPU host running Ollama with Python 3.10+.*

---

## 1. Size Your GPU Before Renting

Grammar-constrained decoding adds negligible VRAM overhead on top of the base model weights and KV cache. Before renting a GPU, estimate weights + KV cache for your target context length with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator).

On [CloudGPU](https://cloudgpu.app), instances use per-minute billing (1-minute minimum, stops when destroyed — see [cloudgpu.app/pricing](https://cloudgpu.app/pricing) for current rates and availability).

---

## 2. Pull a Model & Start Ollama

```bash
ollama serve &
ollama pull qwen2.5:7b
```

---

## 3. Structured Outputs via Pydantic + OpenAI-Compatible SDK

```bash
pip install openai pydantic
```

Create `structured_extract.py`:

```python
from openai import OpenAI
from pydantic import BaseModel

client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="ollama")


class IncidentSummary(BaseModel):
    service: str
    severity: str
    root_cause: str
    action_items: list[str]


resp = client.beta.chat.completions.parse(
    model="qwen2.5:7b",
    messages=[
        {
            "role": "system",
            "content": "Extract a structured incident summary from the log excerpt.",
        },
        {
            "role": "user",
            "content": "2026-12-15 14:02 UTC worker-gpu-3 OOMKilled during batch=32 decode; reduced batch to 16 and enabled FP8 KV cache.",
        },
    ],
    response_format=IncidentSummary,
    temperature=0,
)

parsed = resp.choices[0].message.parsed
print(parsed.model_dump_json(indent=2))
```

Run it:

```bash
python3 structured_extract.py
```

---

## 4. Combining Tool Calling with Structured Outputs

If you pass both `tools` and `response_format` in the same Ollama request, the sampler grammar can force the final JSON schema immediately and prevent the model from emitting tool calls. Use a clean two-step loop instead:

1. **Tool turn:** Call `/v1/chat/completions` with `tools` enabled and **omit** `response_format` until all tool calls finish.
2. **Final structured turn:** Append the tool results to `messages`, omit `tools`, and pass `response_format=IncidentSummary` to guarantee valid JSON on the final answer.

When your batch or extraction run finishes, destroy the GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [cloudgpu.app/pricing](https://cloudgpu.app/pricing)).
