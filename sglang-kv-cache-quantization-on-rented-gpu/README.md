# SGLang FP8 KV Cache Quantization on a Rented GPU

We're the CloudGPU team. This guide shows how to enable FP8 KV cache quantization in SGLang on a rented GPU instance to roughly double KV-cache token capacity for long-context or high-concurrency serving.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## When FP8 KV cache helps

When serving long contexts (32K–128K tokens) or high request concurrency, the KV cache often dominates GPU VRAM. Quantizing the KV cache from BF16/FP16 to FP8 cuts KV memory usage in half, allowing larger batch sizes and higher RadixAttention prefix-cache hit rates on the same GPU.

## 1. Install SGLang

```bash
pip install --upgrade "sglang[all]"
```

## 2. Launch SGLang with FP8 KV cache (`fp8_e5m2`)

`fp8_e5m2` works without offline KV calibration scales and is a good starting point on Hopper / Ada GPUs:

```bash
python3 -m sglang.launch_server \
  --model-path <model-repo> \
  --kv-cache-dtype fp8_e5m2 \
  --mem-fraction-static 0.88 \
  --context-length 65536 \
  --host 0.0.0.0 \
  --port 30000
```

If your checkpoint includes calibrated FP8 KV scaling factors, you can use `--kv-cache-dtype fp8_e4m3` for higher mantissa precision.

## 3. Verify KV cache capacity and test a request

Check the server startup log for the reported `# KV cache tokens` (compare against default `auto` / BF16), then send an OpenAI-compatible request:

```bash
curl http://127.0.0.1:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<model-repo>",
    "messages": [
      {"role": "user", "content": "Explain the difference between fp8_e5m2 and fp8_e4m3 for KV cache quantization."}
    ],
    "max_tokens": 200
  }'
```

## 4. Monitor KV cache utilization

Start the server with `--enable-metrics` and inspect token usage and cache hit rate:

```bash
curl -s http://127.0.0.1:30000/metrics | grep -E "sglang:(token_usage|cache_hit_rate|num_queue_reqs)"
```

If `token_usage` stays near `1.0` and `num_queue_reqs` climbs, either reduce `--context-length`, add GPUs with `--tp <N>`, or scale horizontally behind `sglang-router`.

## Cleanup

Destroy the instance when finished so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
