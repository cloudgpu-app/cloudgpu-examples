# llama.cpp (`llama-server`) KV Cache Quantization (`q8_0` / `q4_0`) on a Rented GPU

We're the CloudGPU team. This guide shows how to enable FlashAttention and quantized KV caches (`-ctk` / `-ctv`) in `llama-server` on a rented GPU instance to fit longer contexts or more parallel slots into VRAM.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## Why quantize the KV cache in `llama-server`

At 32K–128K context lengths or multiple parallel slots (`-np 4`), an FP16 KV cache can consume more VRAM than the quantized model weights themselves. Combining FlashAttention (`-fa`) with `-ctk q8_0 -ctv q8_0` cuts KV cache VRAM roughly in half with minimal perplexity impact.

## 1. Build `llama-server` with CUDA

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server -j
```

## 2. Launch `llama-server` with `q8_0` KV cache and FlashAttention

```bash
./build/bin/llama-server \
  -m /path/to/model-Q4_K_M.gguf \
  -ngl 99 \
  -fa on \
  -ctk q8_0 \
  -ctv q8_0 \
  -c 65536 \
  -np 4 \
  --host 0.0.0.0 \
  --port 8080
```

### Key flags

| Flag | Purpose |
| --- | --- |
| `-fa on` | Enables FlashAttention (required for quantized V cache `-ctv`) |
| `-ctk q8_0` | Quantizes K cache to `q8_0` (or `q4_0` for tighter VRAM) |
| `-ctv q8_0` | Quantizes V cache to `q8_0` (or `q4_0` for tighter VRAM) |
| `-c 65536` | Total context budget shared across all `-np` parallel slots |
| `-np 4` | Number of concurrent request slots (`65536 / 4 = 16384` tokens per slot) |

> Need to estimate total VRAM before choosing a GPU? Try [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 3. Send a test request (OpenAI-compatible)

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local-gguf",
    "messages": [
      {"role": "user", "content": "Explain how -c and -np interact in llama-server."}
    ],
    "max_tokens": 200
  }'
```

## 4. Check slot and KV memory usage

`llama-server` prints the exact `KV buffer size` per device on startup. You can also inspect live slot states at `GET http://127.0.0.1:8080/slots` (enable with `--slots`) or Prometheus metrics at `GET http://127.0.0.1:8080/metrics` (enable with `--metrics`).

## Cleanup

Destroy the instance when finished so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
