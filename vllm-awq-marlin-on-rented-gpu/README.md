# Serve 4-Bit AWQ LLMs with vLLM Marlin Kernels on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

**AWQ (Activation-aware Weight Quantization)** compresses LLM weights to 4-bit integers (`INT4`) with minimal quality loss. Pairing AWQ checkpoints with vLLM's **Marlin** fused dequantization kernels (`awq_marlin`) lets you serve 32B models on a single 24 GB GPU and 70B models on a single 48 GB GPU.

---

## 1. GPU & VRAM Requirements

| Model Size | BF16 Weights | 4-Bit AWQ Weights | Suggested GPU (with KV cache headroom) |
| :--- | :---: | :---: | :--- |
| 7B – 8B | ~16 GB | ~5 GB | Single 24 GB GPU (e.g., RTX 4090) |
| 32B | ~64 GB | ~18–19 GB | Single 24 GB (RTX 4090, short context) or 48 GB (L40S) GPU |
| 70B – 72B | ~140 GB | ~38–40 GB | Single 48 GB (L40S) or 80 GB (H100) GPU |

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

## 3. Serve a 32B AWQ Model with `awq_marlin`

```bash
vllm serve Qwen/Qwen2.5-32B-Instruct-AWQ \
  --quantization awq_marlin \
  --dtype float16 \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.92
```

For a 72B AWQ model on a single 48 GB GPU:

```bash
vllm serve Qwen/Qwen2.5-72B-Instruct-AWQ \
  --quantization awq_marlin \
  --dtype float16 \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.92
```

---

## 4. Test the Endpoint

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-32B-Instruct-AWQ",
    "messages": [
      {"role": "user", "content": "Give a 3-line summary of how AWQ quantization works."}
    ],
    "max_tokens": 160,
    "temperature": 0.2
  }'
```

---

## 5. Quick Troubleshooting

- **`Marlin kernel requires float16`**: Explicitly pass `--dtype float16` (Marlin INT4 kernels target FP16 activations on Ampere/Ada/Hopper).
- **Tight KV cache on 24 GB with 32B**: Cap `--max-model-len 4096` and `--max-num-seqs 16`, or add `--kv-cache-dtype fp8` on Ada/Hopper GPUs to free extra KV cache capacity.

---

## Clean Up

When you finish testing or serving, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
