# Running vLLM Speculative Decoding on a Rented NVIDIA GPU

> *Disclosure: We're the CloudGPU team. This guide works on any CUDA-capable Linux GPU machine (including a rented GPU on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)).*

This guide walks through enabling **speculative decoding** in **vLLM** (both draft-model speculation and n-gram prompt lookup) to lower per-token decode latency on a rented NVIDIA GPU over SSH.

---

## 1. Quick VRAM Sizing

Draft-model speculative decoding loads both the target model and a small draft model into GPU memory; n-gram lookup adds negligible VRAM overhead:

| Setup | Precision | Typical VRAM | Recommended GPU Tier |
| :--- | :--- | :--- | :--- |
| `Qwen/Qwen2.5-7B-Instruct` + `Qwen/Qwen2.5-0.5B-Instruct` draft | `bf16` | ~18–22 GB | 24 GB+ (e.g., RTX 4090 / A10G / L40S) |
| `Qwen/Qwen2.5-32B-Instruct` + `Qwen/Qwen2.5-1.5B-Instruct` draft | `bf16` | ~68–76 GB | 80 GB (e.g., A100 / H100) |
| Any model + n-gram lookup (`method: ngram`) | `bf16` / `fp8` | Same as base model | Matches base model tier |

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

## 3. Start vLLM with Speculative Decoding

### Option A: Draft model (`Qwen2.5-7B-Instruct` + `Qwen2.5-0.5B-Instruct`)

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --speculative-config '{"model": "Qwen/Qwen2.5-0.5B-Instruct", "num_speculative_tokens": 5}' \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --host 0.0.0.0 \
  --port 8000
```

### Option B: N-gram prompt lookup (great for code editing / RAG summarization)

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --speculative-config '{"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4}' \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --host 0.0.0.0 \
  --port 8000
```

---

## 4. Test the OpenAI-Compatible Endpoint

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "messages": [{"role": "user", "content": "Write a Python function to merge two sorted lists."}],
    "max_tokens": 256
  }'
```

---

## 5. Practical Tips for Rented GPUs

- **When speculation helps most**: Low-to-moderate concurrency (memory-bandwidth-bound decoding) and structured tasks like code refactoring or extractive summarization.
- **Stop billing when done**: Destroy the instance after benchmarking or batch serving finishes so per-minute billing stops immediately.

---

## Links

- Deploy a GPU instance: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)
- Current GPU tiers & pricing: [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)
