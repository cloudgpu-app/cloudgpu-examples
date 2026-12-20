# Running vLLM with Context Parallelism for Long-Context Inference on a Rented CloudGPU

We're the CloudGPU team. This guide shows how to deploy [vLLM](https://github.com/vllm-project/vllm) across multiple NVIDIA GPUs with Decode Context Parallelism (DCP) / Tensor Parallelism for long-context inference (64K–256K+ tokens) on CloudGPU.

- GPU VRAM calculator (size weights + KV cache before renting): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)
- Rent multi-GPU instances (per-minute billing, 1-minute minimum, stops when destroyed): [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing: [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)

## 1. Size Your Multi-GPU VRAM Budget First

Long-context serving is dominated by KV cache growth. Use the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) to check weights + KV cache at your target context length and concurrency, then rent a matching multi-GPU instance on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4).

## 2. Launch vLLM with Tensor Parallel + FP8 KV Cache

```bash
vllm serve <hf-model-id> \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 2 \
  --max-model-len 131072 \
  --kv-cache-dtype fp8 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --gpu-memory-utilization 0.88
```

- `--kv-cache-dtype fp8` roughly halves KV cache memory on Ada/Hopper/Blackwell GPUs, doubling effective context length or concurrency.
- Keep `--gpu-memory-utilization` around `0.85–0.88` for long-context chunked prefill so activation peaks do not trigger OOM.

## 3. Verify the OpenAI-Compatible Endpoint

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<hf-model-id>",
    "messages": [{"role": "user", "content": "Summarize how FP8 KV cache helps long-context serving."}],
    "max_tokens": 128
  }'
```

## Notes

- Instance local disks are erased when destroyed; persist any custom configs or logs externally.
- Destroy the instance from the CloudGPU dashboard when finished so per-minute billing stops.
