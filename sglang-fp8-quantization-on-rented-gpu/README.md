# Serve FP8-Quantized LLMs with SGLang on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

**SGLang** supports native FP8 weight and activation quantization (`W8A8`) as well as FP8 KV cache on Ada Lovelace and Hopper GPUs (RTX 4090, L40S, H100), cutting VRAM requirements roughly in half while keeping high decode throughput.

---

## 1. GPU & VRAM Requirements

Native FP8 Tensor Cores require **compute capability >= 8.9** (RTX 4090, L40S, H100).

| Model Size | BF16 Weights | FP8 Weights | Suggested GPU |
| :--- | :---: | :---: | :--- |
| 7B – 8B | ~16 GB | ~8–9 GB | Single 24 GB GPU (e.g., RTX 4090) |
| 14B – 32B | ~28–64 GB | ~14–32 GB | Single 48 GB (L40S) or 80 GB (H100) GPU |
| 70B | ~140 GB | ~70 GB | Single 80 GB (H100) or 2× 48 GB GPUs (`--tp 2`) |

Check live GPU availability and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) or launch directly from [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see `/pricing`).

---

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "sglang[all]>=0.4.3"
```

---

## 3. Serve a Pre-Quantized FP8 Checkpoint or Online FP8

Pre-quantized FP8 checkpoint (auto-detected from `config.json`):

```bash
python3 -m sglang.launch_server \
  --model-path neuralmagic/Meta-Llama-3.1-8B-Instruct-FP8 \
  --host 0.0.0.0 \
  --port 30000 \
  --mem-fraction-static 0.88
```

Or quantize a BF16 checkpoint dynamically to FP8 at load time with FP8 KV cache:

```bash
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-14B-Instruct \
  --quantization fp8 \
  --kv-cache-dtype fp8_e5m2 \
  --host 0.0.0.0 \
  --port 30000 \
  --mem-fraction-static 0.88
```

---

## 4. Test the Endpoint

```bash
curl http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "neuralmagic/Meta-Llama-3.1-8B-Instruct-FP8",
    "messages": [
      {"role": "user", "content": "List three advantages of FP8 quantization on Ada and Hopper GPUs."}
    ],
    "max_tokens": 180,
    "temperature": 0.2
  }'
```

---

## Clean Up

When you finish testing or serving, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
