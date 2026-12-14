# Serve Structured JSON & Regex Outputs with SGLang on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

**SGLang** integrates the **xgrammar** compressed finite-state machine backend for fast constrained decoding — enforcing JSON Schema, regular expressions, and EBNF grammars directly in `/v1/chat/completions` with minimal decode overhead on a rented GPU.

---

## 1. GPU & VRAM Requirements

| Model Size | Precision | Suggested GPU |
| :--- | :---: | :--- |
| 7B – 8B | BF16 / FP8 | Single 24 GB GPU (e.g., RTX 4090) |
| 14B – 32B | FP8 / AWQ | Single 48 GB (L40S) or 80 GB (H100) GPU |
| 70B | FP8 | Single 80 GB GPU (H100) or 2× 48 GB GPUs (`--tp 2`) |

Check live GPU availability and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) or launch directly from [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see `/pricing`).

---

## 2. Environment Setup & Server Launch

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "sglang[all]>=0.4.3"
```

Launch SGLang with the `xgrammar` backend:

```bash
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-7B-Instruct \
  --grammar-backend xgrammar \
  --host 0.0.0.0 \
  --port 30000 \
  --mem-fraction-static 0.88
```

---

## 3. Enforce a JSON Schema via `response_format`

```bash
curl http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "messages": [
      {"role": "user", "content": "Extract GPU model and VRAM GB from: Running Qwen2.5-32B AWQ on an L40S with 48GB VRAM."}
    ],
    "temperature": 0.0,
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "gpu_spec",
        "schema": {
          "type": "object",
          "properties": {
            "gpu_model": {"type": "string"},
            "vram_gb": {"type": "integer"}
          },
          "required": ["gpu_model", "vram_gb"],
          "additionalProperties": false
        }
      }
    }
  }'
```

---

## 4. Quick Troubleshooting

- **First request with a new schema takes slightly longer**: SGLang compiles and caches the grammar FSM on first use; subsequent requests using the same schema reuse the compiled mask.
- **Combining with RadixAttention**: Keep your system prompt identical across requests so both the prefix KV cache and the compiled grammar mask are reused.

---

## Clean Up

When you finish testing or serving, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
