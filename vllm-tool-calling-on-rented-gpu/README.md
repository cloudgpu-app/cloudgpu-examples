# Serve Function & Tool-Calling LLMs with vLLM on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

vLLM supports native **tool / function calling** over its OpenAI-compatible `/v1/chat/completions` endpoint, enabling agent frameworks and custom tool loops to call local models without changing client code. This guide shows how to launch a tool-calling server on a rented GPU and verify a structured tool call.

---

## 1. GPU & VRAM Requirements

| Model | Precision | Suggested GPU |
| :--- | :---: | :--- |
| `Qwen/Qwen2.5-7B-Instruct` | BF16 | Single 24 GB GPU (e.g., RTX 4090) |
| `Qwen/Qwen2.5-14B-Instruct` / `32B-Instruct` | FP8 / BF16 | Single 48 GB (L40S) or 80 GB (H100) GPU |
| `Qwen/Qwen2.5-72B-Instruct` (FP8) | FP8 | Single 80 GB GPU (H100) or 2× 48 GB GPUs (`-tp 2`) |

Check live GPU availability and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) or launch directly from [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see `/pricing`).

---

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "vllm>=0.6.4"
```

---

## 3. Launch vLLM with Auto Tool Choice

For Qwen2.5 models, enable the `hermes` tool-call parser:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90
```

Common `--tool-call-parser` choices by model family:
- **Qwen2.5 / Nous Hermes**: `--tool-call-parser hermes`
- **Llama 3.1 / 3.2 / 3.3**: `--tool-call-parser llama3_json`
- **Mistral**: `--tool-call-parser mistral`

---

## 4. Test a Tool Call

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "messages": [
      {"role": "user", "content": "What is the current GPU utilization on node-03?"}
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_gpu_metrics",
          "description": "Fetch live GPU utilization and VRAM usage for a node.",
          "parameters": {
            "type": "object",
            "properties": {
              "node_id": {"type": "string", "description": "Cluster node identifier"}
            },
            "required": ["node_id"]
          }
        }
      }
    ],
    "tool_choice": "auto"
  }'
```

The response returns `choices[0].message.tool_calls` with `"name": "get_gpu_metrics"` and parsed JSON `arguments` (`{"node_id": "node-03"}`).

---

## 5. Quick Troubleshooting

- **Model outputs raw `<tool_call>` text instead of `tool_calls`**: Confirm both `--enable-auto-tool-choice` and the matching `--tool-call-parser` flag are set.
- **Tool arguments fail JSON parsing**: Lower `temperature` to `0.0`–`0.2` or combine tool calling with a larger 14B/32B model for complex nested schemas.

---

## Clean Up

When you finish testing or serving, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
