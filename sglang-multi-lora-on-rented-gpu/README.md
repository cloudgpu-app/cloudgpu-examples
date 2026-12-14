# Serve Multiple LoRA Adapters with SGLang on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

**SGLang** supports batched multi-LoRA serving (`--lora-paths`), letting one base model instance on a rented GPU serve multiple task-specific or customer-specific LoRA adapters in parallel without duplicating base weights in VRAM.

---

## 1. GPU & VRAM Requirements

| Base Model + Adapters | Precision | Suggested GPU |
| :--- | :---: | :--- |
| 7B – 8B + up to 8 LoRA adapters | BF16 / FP8 | Single 24 GB GPU (e.g., RTX 4090) |
| 14B – 32B + multiple LoRA adapters | FP8 / AWQ | Single 48 GB (L40S) or 80 GB (H100) GPU |

Check live GPU availability and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) or launch directly from [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see `/pricing`).

---

## 2. Environment Setup & Server Launch

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "sglang[all]>=0.4.3"
```

Launch SGLang with named LoRA adapter paths (Hugging Face repo IDs or local directories):

```bash
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-7B-Instruct \
  --lora-paths sql=./adapters/qwen25-sql summarize=./adapters/qwen25-summarize \
  --max-loras-per-batch 4 \
  --host 0.0.0.0 \
  --port 30000 \
  --mem-fraction-static 0.85
```

---

## 3. Route Requests to a Specific LoRA Adapter

Pass `"lora_path": "sql"` (or the base model with no `lora_path`) on `/generate` or `/v1/chat/completions`:

```bash
curl http://localhost:30000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Convert to SQL: count active users signed up in the last 7 days.",
    "lora_path": "sql",
    "sampling_params": {"max_new_tokens": 128, "temperature": 0.0}
  }'
```

---

## Clean Up

When you finish testing or serving, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
