# vLLM FP8 KV Cache Quantization on a Rented GPU

Double effective KV cache capacity and raise concurrent request throughput on Hopper/Ada/Blackwell rented GPUs using vLLM's `--kv-cache-dtype fp8` option.

> Maintained by the CloudGPU team. Plan model weights + KV cache headroom before renting with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).

## Prerequisites

- A rented Linux GPU instance with NVIDIA Ada (RTX 4090, L40S), Hopper (H100/H200), or Blackwell GPU and CUDA 12.x.
- `vllm` installed (`pip install -U vllm`).

## 1. Launch vLLM with FP8 KV Cache

Use `--kv-cache-dtype fp8` (defaults to `fp8_e4m3` on CUDA) together with `--calculate-kv-scales` when dynamic scaling is preferred over static calibration scales:

```bash
vllm serve Qwen/Qwen2.5-32B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --kv-cache-dtype fp8 \
  --calculate-kv-scales \
  --gpu-memory-utilization 0.90 \
  --max-model-len 32768 \
  --enable-prefix-caching
```

## 2. Verify with the OpenAI-Compatible Endpoint

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-32B-Instruct",
    "messages": [{"role": "user", "content": "Summarize FP8 E4M3 vs BF16 for KV cache."}],
    "max_tokens": 256
  }'
```

## Tuning Checklist

- **Check hardware support**: Native FP8 tensor/attention paths perform best on SM89+ (Ada/Hopper/Blackwell). On older architectures, benchmark against `auto` (BF16/FP16) to verify net throughput gain.
- **Watch accuracy on long-context retrieval**: Run a quick needle-in-a-haystack or domain eval after enabling `--kv-cache-dtype fp8`; if sensitive, supply calibrated KV scales via `--quantization-param-path`.
- **Combine with prefix caching**: Pairing `--kv-cache-dtype fp8` with `--enable-prefix-caching` maximizes shared prompt retention under high concurrency.
