# Tune vLLM Chunked Prefill & Prefix Caching on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

When serving mixed workloads (long RAG/agent prompts alongside interactive chat), two vLLM flags dramatically improve tail latency and throughput: **Automatic Prefix Caching (`--enable-prefix-caching`)** reuses KV cache blocks for shared system prompts/documents, and **Chunked Prefill (`--enable-chunked-prefill`)** splits long prefills into bounded chunks so concurrent decode tokens do not stall.

---

## 1. GPU & VRAM Requirements

Automatic Prefix Caching keeps evicted KV blocks in spare GPU VRAM until overwritten, so leaving comfortable KV cache headroom improves hit rates.

| Model Size | Precision | Suggested GPU |
| :--- | :---: | :--- |
| 7B – 8B | BF16 / FP8 | Single 24 GB GPU (e.g., RTX 4090) |
| 14B – 32B | FP8 / AWQ | Single 48 GB (L40S) or 80 GB (H100) GPU |
| 70B | FP8 | Single 80 GB GPU (H100) or 2× 48 GB GPUs (`-tp 2`) |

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

## 3. Launch vLLM with Prefix Caching + Chunked Prefill

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --max-num-batched-tokens 2048 \
  --max-num-seqs 64 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90 \
  --host 0.0.0.0 \
  --port 8000
```

### Tuning `--max-num-batched-tokens`
- **Lower (1024–2048)**: Tighter inter-token latency (ITL) for interactive streaming when long prompts arrive concurrently.
- **Higher (4096–8192)**: Higher total prefill throughput for offline batch or heavy RAG ingestion workloads.

---

## 4. Check Prefix Cache Hit Rate

Query vLLM's Prometheus endpoint while sending requests with a shared system prompt:

```bash
curl -s http://localhost:8000/metrics | grep -E "gpu_prefix_cache_hit_rate|num_requests_running"
```

---

## 5. Quick Troubleshooting

- **Prefix cache hit rate stays near 0%**: Make sure dynamic fields (timestamps, request IDs, user-specific dates) are placed *after* the static system prompt and tool definitions.
- **Memory pressure under high concurrency**: Add `--kv-cache-dtype fp8` on Ada/Hopper GPUs to fit more cached prefix blocks in the same VRAM.

---

## Clean Up

When you finish benchmarking or serving, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
