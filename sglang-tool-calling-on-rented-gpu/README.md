# Serve Function & Tool-Calling LLMs with SGLang on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

**SGLang** supports native function/tool-call parsing over its OpenAI-compatible `/v1/chat/completions` endpoint, pairing RadixAttention prefix caching for shared tool schemas with structured JSON tool arguments on a rented GPU.

---

## 1. GPU & VRAM Requirements

| Model | Precision | Suggested GPU |
| :--- | :---: | :--- |
| `Qwen/Qwen2.5-7B-Instruct` | BF16 | Single 24 GB GPU (e.g., RTX 4090) |
| `Qwen/Qwen2.5-14B-Instruct` / `32B-Instruct` | FP8 / AWQ | Single 48 GB (L40S) or 80 GB (H100) GPU |
| `Qwen/Qwen2.5-72B-Instruct` (FP8) | FP8 | Single 80 GB (H100) or 2× 48 GB GPUs (`--tp 2`) |

Check live GPU availability and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) or launch directly from [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see `/pricing`).

---

## 2. Environment Setup & Server Launch

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "sglang[all]>=0.4.3"
```

Launch SGLang with `--tool-call-parser qwen25` (or `llama3` / `mistral` for other model families):

```bash
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-7B-Instruct \
  --tool-call-parser qwen25 \
  --host 0.0.0.0 \
  --port 30000 \
  --mem-fraction-static 0.88
```

---

## 3. Test a Tool Call

```bash
curl http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "messages": [
      {"role": "user", "content": "Check the VRAM usage on GPU 0."}
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "check_vram",
          "description": "Return used and free VRAM in GB for a GPU index.",
          "parameters": {
            "type": "object",
            "properties": {
              "gpu_index": {"type": "integer"}
            },
            "required": ["gpu_index"]
          }
        }
      }
    ],
    "tool_choice": "auto",
    "temperature": 0.0
  }'
```

The response populates `choices[0].message.tool_calls` with `"name": "check_vram"` and `"arguments": "{\"gpu_index\": 0}"`.

---

## Clean Up

When you finish testing or serving, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
