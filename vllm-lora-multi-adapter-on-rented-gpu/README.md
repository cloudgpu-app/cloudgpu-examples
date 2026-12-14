# Serving Multiple LoRA Adapters with vLLM on a Rented NVIDIA GPU

> *Disclosure: We're the CloudGPU team. This guide works on any CUDA-capable Linux GPU machine (including a rented GPU on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)).*

This guide walks through serving **multiple LoRA adapters** concurrently on a single base model using **vLLM** (`--enable-lora`) on a rented NVIDIA GPU over SSH—letting you route per-request adapters without paying for separate GPU instances per fine-tune.

---

## 1. Quick VRAM Sizing

vLLM shares one copy of the base model weights in VRAM and swaps/caches lightweight LoRA adapter weights dynamically:

| Base Model + Active LoRAs | Precision | Typical VRAM | Recommended GPU Tier |
| :--- | :--- | :--- | :--- |
| `Qwen/Qwen2.5-7B-Instruct` + 4–8 LoRAs (`rank<=64`) | `bf16` | ~18–22 GB | 24 GB+ (e.g., RTX 4090 / A10G / L40S) |
| `Qwen/Qwen2.5-32B-Instruct` + 4–8 LoRAs (`rank<=64`) | `bf16` | ~68–76 GB | 80 GB (e.g., A100 / H100) |

> Check current GPU availability and per-minute rates on the [CloudGPU pricing page](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed).

---

## 2. Environment Setup

SSH into your GPU instance and install vLLM:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "vllm>=0.7.2"
```

---

## 3. Start vLLM with Multi-LoRA Enabled

Pass `--enable-lora` and mount one or more local or Hugging Face LoRA adapters via `--lora-modules`:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --enable-lora \
  --max-loras 4 \
  --max-lora-rank 64 \
  --lora-modules sql-helper=./adapters/sql-lora json-extractor=./adapters/json-lora \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --host 0.0.0.0 \
  --port 8000
```

---

## 4. Route Requests to Specific Adapters

Set `model` in the OpenAI-compatible request body to either the base model name or any mounted LoRA adapter name:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "sql-helper",
    "messages": [{"role": "user", "content": "Write a SQL query to count daily active users by country."}],
    "max_tokens": 256
  }'
```

---

## 5. Practical Tips for Rented GPUs

- **Match `--max-lora-rank` to your adapters**: Keep `--max-lora-rank` at the highest rank you actually trained (e.g. `16`, `32`, or `64`) so vLLM does not over-reserve adapter buffers.
- **Stop billing when done**: Destroy the instance after evaluation or batch inference finishes so per-minute billing stops immediately.

---

## Links

- Deploy a GPU instance: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)
- Current GPU tiers & pricing: [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)
