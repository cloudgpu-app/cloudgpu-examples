# Serve Quantized GGUF Checkpoints with vLLM on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

vLLM can load single-file **GGUF** quantizations (`Q4_K_M`, `Q6_K`, `Q8_0`) directly while still giving you continuous batching, PagedAttention, and an OpenAI-compatible HTTP server. This is useful when you already standardized on GGUF artifacts for local development and want to scale them up on a rented GPU.

---

## 1. GPU & VRAM Requirements

| Model Size | GGUF Quant | Approx. Weight Size | Suggested GPU |
| :--- | :---: | :---: | :--- |
| 7B – 8B | `Q4_K_M` / `Q8_0` | ~5–8 GB | Single 24 GB GPU (e.g., RTX 4090) |
| 32B | `Q4_K_M` | ~19–20 GB | Single 24 GB (short context) or 48 GB (L40S) GPU |
| 70B | `Q4_K_M` | ~42 GB | Single 48 GB (L40S) or 80 GB (H100) GPU |

Check live GPU availability and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) or launch directly from [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see `/pricing`).

---

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "vllm>=0.6.4" huggingface_hub
```

---

## 3. Download a GGUF File and Serve with vLLM

Download a quantized `.gguf` file:

```bash
huggingface-cli download Qwen/Qwen2.5-7B-Instruct-GGUF \
  qwen2.5-7b-instruct-q4_k_m.gguf \
  --local-dir ./models
```

Pass the local `.gguf` path together with `--tokenizer` pointing to the base model's tokenizer (faster and avoids GGUF tokenizer conversion issues):

```bash
vllm serve ./models/qwen2.5-7b-instruct-q4_k_m.gguf \
  --tokenizer Qwen/Qwen2.5-7B-Instruct \
  --served-model-name qwen2.5-7b-gguf \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90
```

---

## 4. Test the Endpoint

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5-7b-gguf",
    "messages": [
      {"role": "user", "content": "Compare Q4_K_M and Q8_0 GGUF quantization in two sentences."}
    ],
    "max_tokens": 128,
    "temperature": 0.2
  }'
```

---

## 5. Quick Troubleshooting

- **Split GGUF files (`-00001-of-00002.gguf`)**: Merge split shards with `llama-gguf-split --merge` into a single `.gguf` file before passing it to `vllm serve`.
- **Higher concurrency throughput**: If you do not specifically need GGUF compatibility, prefer `awq_marlin` or `fp8` checkpoints for higher multi-user throughput in vLLM.

---

## Clean Up

When you finish testing or serving, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
