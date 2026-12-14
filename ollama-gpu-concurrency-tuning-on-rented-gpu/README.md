# Ollama Concurrency & KV Cache Tuning on a Rented GPU

We're the CloudGPU team. This guide shows how to tune Ollama's environment variables (`OLLAMA_NUM_PARALLEL`, `OLLAMA_MAX_LOADED_MODELS`, `OLLAMA_FLASH_ATTENTION`, `OLLAMA_KV_CACHE_TYPE`) on a rented GPU instance for higher throughput under concurrent traffic.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## 1. Launch `ollama serve` with tuned environment variables

```bash
export OLLAMA_HOST=0.0.0.0:11434
export OLLAMA_NUM_PARALLEL=4
export OLLAMA_MAX_LOADED_MODELS=2
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_KV_CACHE_TYPE=q8_0
export OLLAMA_KEEP_ALIVE=15m

ollama serve
```

### Key environment variables

| Variable | Effect |
| --- | --- |
| `OLLAMA_NUM_PARALLEL` | Max concurrent requests per loaded model (multiplies KV cache VRAM proportionally) |
| `OLLAMA_MAX_LOADED_MODELS` | Max models kept resident in VRAM simultaneously |
| `OLLAMA_FLASH_ATTENTION=1` | Enables FlashAttention (required for quantized KV cache) |
| `OLLAMA_KV_CACHE_TYPE=q8_0` | Quantizes KV cache to `q8_0` (or `q4_0` for tighter VRAM) |
| `OLLAMA_KEEP_ALIVE=15m` | Keeps models warm in VRAM between bursts instead of unloading after 5 minutes |

> Estimate VRAM for your model size + parallel slots before picking a GPU with [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Pull a model and verify GPU offload

```bash
ollama pull <model-tag>
ollama run <model-tag> "Say ready"
ollama ps
```

Confirm `PROCESSOR` in `ollama ps` shows `100% GPU`. If it shows a CPU/GPU split, lower `OLLAMA_NUM_PARALLEL` or context length (`num_ctx`) so the entire model and KV cache stay in VRAM.

## 3. Send concurrent OpenAI-compatible requests

```bash
for i in 1 2 3 4; do
  curl -s http://127.0.0.1:11434/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d "{
      \"model\": \"<model-tag>\",
      \"messages\": [{\"role\": \"user\", \"content\": \"Give one tip for GPU memory budgeting (#$i).\"}],
      \"max_tokens\": 80
    }" | jq -r '.choices[0].message.content' &
done
wait
```

## Cleanup

Destroy the instance when finished so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
