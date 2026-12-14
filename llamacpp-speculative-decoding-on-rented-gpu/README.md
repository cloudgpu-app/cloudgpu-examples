# llama.cpp (`llama-server`) Speculative Decoding on a Rented GPU

We're the CloudGPU team. This guide shows how to run `llama-server` with a small GGUF draft model (`-md`) alongside a larger target GGUF model on a rented GPU instance to speed up low-concurrency generation over the OpenAI-compatible API.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## Requirements

- Target and draft GGUF files must share the **same tokenizer / vocabulary** (for example, a 32B target and a 0.5B–1.5B draft from the same model family).
- Enough GPU VRAM to hold both the target model weights, draft model weights, and KV caches. Estimate VRAM before picking a GPU with [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 1. Build `llama-server` with CUDA

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server -j
```

## 2. Launch `llama-server` with a draft model

```bash
./build/bin/llama-server \
  -m /path/to/target-model-Q4_K_M.gguf \
  -md /path/to/draft-model-Q4_K_M.gguf \
  -ngl 99 \
  -ngld 99 \
  --draft-max 16 \
  --draft-min 4 \
  --draft-p-min 0.75 \
  -c 16384 \
  --host 0.0.0.0 \
  --port 8080
```

### Key flags

| Flag | Purpose |
| --- | --- |
| `-m` | Path to the target GGUF model |
| `-md` | Path to the smaller draft GGUF model (same tokenizer) |
| `-ngl 99` / `-ngld 99` | Offload all target and draft layers to GPU |
| `--draft-max` / `--draft-min` | Maximum and minimum candidate tokens proposed per step |
| `--draft-p-min` | Minimum draft token probability threshold before stopping a draft chain |

## 3. Send an OpenAI-compatible request

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "target-model",
    "messages": [
      {"role": "user", "content": "Write a bash one-liner to check GPU memory usage every 2 seconds."}
    ],
    "temperature": 0.0,
    "max_tokens": 256
  }'
```

## 4. Check acceptance rate and tokens/sec

Inspect the `timings` object in the response (or `llama-server` stdout logs) to compare `predicted_per_second` with and without `-md`. If the draft acceptance rate is low on your workload, tighten `--draft-p-min` (e.g. `0.85`) or lower `--draft-max` (e.g. `8`).

## Cleanup

Destroy the instance when finished so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
