# llama.cpp (`llama-server`) LoRA Hot-Swapping on a Rented GPU

We're the CloudGPU team. This guide shows how to load multiple GGUF LoRA adapters into `llama-server` on a rented GPU instance and dynamically adjust adapter scales at runtime via `/lora-adapters` without restarting the server.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## 1. Launch `llama-server` with LoRA adapters preloaded

Use `--lora-init-without-apply` so adapters are loaded into memory with scale `0.0` at startup and activated only when requested:

```bash
./build/bin/llama-server \
  -m /path/to/base-model-Q4_K_M.gguf \
  --lora /path/to/adapter-code-f16.gguf \
  --lora /path/to/adapter-sql-f16.gguf \
  --lora-init-without-apply \
  -ngl 99 \
  -fa on \
  -c 16384 \
  --host 0.0.0.0 \
  --port 8080
```

## 2. Inspect loaded adapters

```bash
curl -s http://127.0.0.1:8080/lora-adapters
```

Each adapter is returned with an integer `id`, `path`, and current `scale`.

## 3. Activate or blend adapters at runtime

Enable adapter `0` at full strength (`1.0`) and disable adapter `1` (`0.0`):

```bash
curl -X POST http://127.0.0.1:8080/lora-adapters \
  -H "Content-Type: application/json" \
  -d '[
    {"id": 0, "scale": 1.0},
    {"id": 1, "scale": 0.0}
  ]'
```

Then send a normal OpenAI-compatible request:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "base-model",
    "messages": [
      {"role": "user", "content": "Write a concise Python retry decorator with exponential backoff."}
    ],
    "max_tokens": 256
  }'
```

## 4. Operational note

Updating `/lora-adapters` changes the active adapter scales globally for subsequent requests on that `llama-server` instance. If you need per-request multi-tenant LoRA routing under concurrent traffic, consider running separate `llama-server` ports or using vLLM / SGLang multi-LoRA serving.

## Cleanup

Destroy the instance when finished so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
