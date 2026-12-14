# Serve Reasoning Models with vLLM Reasoning Parser on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

Reasoning models such as **DeepSeek-R1-Distill** and **QwQ** emit chain-of-thought tokens wrapped in `<think>...</think>` tags before the final answer. vLLM's built-in **reasoning parser** separates those tokens into a dedicated `reasoning_content` field on the OpenAI-compatible `/v1/chat/completions` response so downstream apps do not have to parse raw tags.

---

## 1. GPU & VRAM Requirements

| Model | Precision | Suggested GPU |
| :--- | :---: | :--- |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | BF16 | Single 24 GB GPU (e.g., RTX 4090) |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B` / `32B` | FP8 / BF16 | Single 48 GB (L40S) or 80 GB (H100) GPU |
| `deepseek-ai/DeepSeek-R1-Distill-Llama-70B` (FP8) | FP8 | Single 80 GB GPU (H100) or 2× 48 GB GPUs (`-tp 2`) |

Check live GPU availability and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) or launch directly from [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see `/pricing`).

---

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "vllm>=0.7.2"
```

---

## 3. Launch vLLM with the Reasoning Parser

```bash
vllm serve deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --enable-reasoning \
  --reasoning-parser deepseek_r1 \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90
```

---

## 4. Test `reasoning_content` vs `content`

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "messages": [
      {"role": "user", "content": "How many r characters are in strawberry?"}
    ],
    "max_tokens": 512,
    "temperature": 0.6
  }'
```

The JSON response splits the output cleanly:
- `choices[0].message.reasoning_content`: internal chain-of-thought text
- `choices[0].message.content`: final user-facing answer

When streaming (`"stream": true`), vLLM emits `delta.reasoning_content` chunks first, followed by `delta.content` chunks.

---

## 5. Quick Troubleshooting

- **`reasoning_content` is `null`**: Confirm `--enable-reasoning --reasoning-parser deepseek_r1` are both passed and `max_tokens` is large enough for the model to close `</think>` before truncation.
- **Repetitive reasoning loops**: Use `temperature: 0.6` and `top_p: 0.95` (recommended for DeepSeek-R1-Distill models instead of greedy `temperature: 0`).

---

## Clean Up

When you finish testing or serving, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
