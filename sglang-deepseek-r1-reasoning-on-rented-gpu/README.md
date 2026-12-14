# Serve DeepSeek-R1-Distill Reasoning Models with SGLang on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

**SGLang** includes a built-in `--reasoning-parser deepseek-r1` that splits `<think>...</think>` chain-of-thought blocks into `reasoning_content` and the final answer into `content` on the OpenAI-compatible `/v1/chat/completions` endpoint.

---

## 1. GPU & VRAM Requirements

| Model | Precision | Suggested GPU |
| :--- | :---: | :--- |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | BF16 | Single 24 GB GPU (e.g., RTX 4090) |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B` / `32B` | FP8 / AWQ | Single 48 GB (L40S) or 80 GB (H100) GPU |
| `deepseek-ai/DeepSeek-R1-Distill-Llama-70B` (FP8) | FP8 | Single 80 GB (H100) or 2× 48 GB GPUs (`--tp 2`) |

Check live GPU availability and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) or launch directly from [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see `/pricing`).

---

## 2. Environment Setup & Server Launch

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "sglang[all]>=0.4.3"
```

Launch SGLang with the DeepSeek-R1 reasoning parser:

```bash
python3 -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --reasoning-parser deepseek-r1 \
  --host 0.0.0.0 \
  --port 30000 \
  --mem-fraction-static 0.88
```

---

## 3. Test `reasoning_content` vs `content`

```bash
curl http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "messages": [
      {"role": "user", "content": "If a GPU bills per minute with a 1-minute minimum, how many minutes are billed for a 95-second job?"}
    ],
    "max_tokens": 512,
    "temperature": 0.6
  }'
```

The response populates `choices[0].message.reasoning_content` with the chain-of-thought trace and `choices[0].message.content` with the concise answer.

---

## Clean Up

When you finish testing or serving, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
