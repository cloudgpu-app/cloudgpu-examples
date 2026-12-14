# Enforce Regex, Choice & Grammar Outputs with vLLM on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

Beyond JSON Schema, vLLM supports **constrained decoding** for **regular expressions (`guided_regex`)**, **fixed label sets (`guided_choice`)**, and **context-free grammars (`guided_grammar`)** via `extra_body` on `/v1/chat/completions`. This guarantees every response matches your exact syntax on the first pass — useful for classification pipelines, strict ID extraction, and DSL generation on a rented GPU.

---

## 1. GPU & VRAM Requirements

| Model Size | Precision | Suggested GPU |
| :--- | :---: | :--- |
| 7B – 8B | BF16 / FP8 | Single 24 GB GPU (e.g., RTX 4090) |
| 14B – 32B | FP8 / AWQ | Single 48 GB (L40S) or 80 GB (H100) GPU |

Check live GPU availability and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) or launch directly from [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see `/pricing`).

---

## 2. Environment Setup & Server Launch

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "vllm>=0.6.4"
```

Start vLLM with the default `xgrammar` guided-decoding backend:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --guided-decoding-backend xgrammar \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90
```

---

## 3. Fixed-Label Classification (`guided_choice`)

Guarantee the model outputs one of an exact list of labels:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "messages": [
      {"role": "user", "content": "Classify the sentiment: The deployment finished cleanly and latency dropped by 40%."}
    ],
    "guided_choice": ["positive", "neutral", "negative"],
    "temperature": 0.0
  }'
```

---

## 4. Regex-Constrained Extraction (`guided_regex`)

Force output to match an exact pattern (for example, an ISO-8601 date `YYYY-MM-DD`):

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "messages": [
      {"role": "user", "content": "Extract the release date in YYYY-MM-DD format: Version 2.4 shipped on March 5, 2026."}
    ],
    "guided_regex": "\\d{4}-\\d{2}-\\d{2}",
    "temperature": 0.0
  }'
```

---

## 5. EBNF Grammar (`guided_grammar`)

Restrict output to a small custom grammar (e.g., `KEY=VALUE` lines):

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "messages": [
      {"role": "user", "content": "Output a single GPU config line for 2 GPUs."}
    ],
    "guided_grammar": "root ::= \"GPUS=\" [1-8]",
    "temperature": 0.0
  }'
```

---

## Clean Up

When you finish testing or serving, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
