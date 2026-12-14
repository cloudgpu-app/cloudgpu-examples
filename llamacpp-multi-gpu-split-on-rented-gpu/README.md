# llama.cpp (`llama-server`) Multi-GPU Split (`--split-mode` & `--tensor-split`) on Rented GPUs

We're the CloudGPU team. This guide shows how to split large GGUF checkpoints across multiple GPUs in `llama-server` using `--split-mode` and `--tensor-split` on a multi-GPU rented instance.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## 1. Check visible GPUs

```bash
nvidia-smi --query-gpu=index,name,memory.total --format=csv
```

## 2. Launch `llama-server` across multiple GPUs

### Layer split (default, lowest cross-GPU traffic)

`--split-mode layer` places contiguous blocks of transformer layers on each GPU. It works reliably over PCIe:

```bash
./build/bin/llama-server \
  -m /path/to/large-model-Q4_K_M.gguf \
  -ngl 99 \
  --split-mode layer \
  --tensor-split 1,1 \
  -fa on \
  -c 32768 \
  --host 0.0.0.0 \
  --port 8080
```

### Row split (tensor-parallel style)

`--split-mode row` splits matrices across GPUs for higher parallelism on fast interconnects (such as NVLink):

```bash
./build/bin/llama-server \
  -m /path/to/large-model-Q4_K_M.gguf \
  -ngl 99 \
  --split-mode row \
  --tensor-split 1,1 \
  -fa on \
  -c 32768 \
  --host 0.0.0.0 \
  --port 8080
```

### Key flags

| Flag | Purpose |
| --- | --- |
| `--split-mode layer` | Splits layers sequentially across GPUs (recommended over PCIe) |
| `--split-mode row` | Splits rows across GPUs (benefits from high-bandwidth GPU interconnects) |
| `--tensor-split 1,1` | Relative VRAM ratio per GPU (e.g. `1,1,1,1` for 4 equal GPUs, or `2,1` for asymmetric GPUs) |
| `--main-gpu 0` | Selects which GPU holds small scratch buffers and embeddings when needed |

> Estimate total VRAM across GPUs before renting with [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 3. Verify layer distribution and test

Check `llama-server` startup logs for `offloaded X/X layers to GPU` and per-device `CUDA0`/`CUDA1` buffer allocations, then send a test request:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "large-gguf",
    "messages": [
      {"role": "user", "content": "Compare layer split and row split in llama.cpp."}
    ],
    "max_tokens": 200
  }'
```

## Cleanup

Destroy the instance when finished so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
