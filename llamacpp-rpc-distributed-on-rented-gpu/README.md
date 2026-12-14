# llama.cpp (`rpc-server` + `llama-server`) Distributed Inference Across Rented GPUs

We're the CloudGPU team. This guide shows how to pool VRAM across two rented GPU instances using llama.cpp's RPC backend (`rpc-server` + `llama-server --rpc`) when a GGUF model exceeds a single machine's GPU memory.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## 1. Build llama.cpp with CUDA + RPC enabled (on both nodes)

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DGGML_RPC=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target rpc-server llama-server -j
```

## 2. Start `rpc-server` on the worker node

Bind `rpc-server` to a private/tunneled interface (avoid exposing unauthenticated RPC ports directly to the public internet; use an SSH tunnel or WireGuard between instances):

```bash
./build/bin/rpc-server -H 127.0.0.1 -p 50052
```

On the coordinator node, forward port `50052` to the worker over SSH:

```bash
ssh -N -L 50052:127.0.0.1:50052 user@<worker-host> &
```

## 3. Launch `llama-server` with `--rpc` on the coordinator node

```bash
./build/bin/llama-server \
  -m /path/to/large-model-Q4_K_M.gguf \
  --rpc 127.0.0.1:50052 \
  -ngl 99 \
  -fa on \
  -c 16384 \
  --host 0.0.0.0 \
  --port 8080
```

`llama-server` automatically discovers the remote GPU VRAM reported by `rpc-server` and splits layers across the local GPU and the remote RPC worker.

## 4. Test the OpenAI-compatible endpoint

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "distributed-gguf",
    "messages": [
      {"role": "user", "content": "Explain how RPC layer splitting differs from single-node tensor parallelism."}
    ],
    "max_tokens": 200
  }'
```

## 5. Performance note

RPC inference sends layer activations over the network between nodes, so latency is sensitive to inter-node RTT and bandwidth. Whenever a single multi-GPU instance has enough VRAM for your model, prefer a single-node multi-GPU split (`--split-mode layer`) over cross-node RPC. Estimate VRAM first with [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## Cleanup

Destroy all rented instances when finished so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
