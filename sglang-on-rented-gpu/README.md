# Running SGLang on a Rented CloudGPU Instance

We're the CloudGPU team. This guide shows how to deploy [SGLang](https://github.com/sgl-project/sglang) with an OpenAI-compatible API endpoint on a rented CloudGPU GPU, size VRAM before launching, and verify throughput and client requests.

- GPU VRAM calculator (weights, KV cache & concurrency sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)
- LLM inference GPU rental: [Rent GPU for LLM Inference](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=github&utm_medium=github&utm_campaign=v4)
- Live GPU inventory & pricing (per-minute billing, 1-minute minimum, stops when destroyed): [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4) · [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)

## Step 1: Estimate VRAM and Launch a GPU

Check how much VRAM your target model, quantization (FP16/BF16, FP8, INT4), context length, and concurrency require with the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).

Check live GPU availability at [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4) and launch a PyTorch / CUDA instance. Billing is per minute, 1-minute minimum, and stops when the instance is destroyed (see [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)).

## Step 2: Install SGLang

SSH into your CloudGPU instance and install SGLang:

```bash
pip install -U "sglang[all]"
```

Verify GPU visibility:

```bash
nvidia-smi
python -c "import sglang; print(sglang.__version__)"
```

## Step 3: Launch the OpenAI-Compatible Server

Start SGLang's OpenAI-compatible HTTP server (single GPU example):

```bash
python -m sglang.launch_server \
  --model-path Qwen/Qwen3-8B \
  --host 0.0.0.0 \
  --port 30000 \
  --mem-fraction-static 0.85 \
  --api-key "$SGLANG_API_KEY"
```

For multi-GPU models, add `--tp <num_gpus>` (for example, `--tp 2` or `--tp 4`). If you need more KV-cache headroom for long contexts, add `--kv-cache-dtype fp8_e5m2` on supported GPUs.

## Step 4: Call the Endpoint

Query your instance using `curl` or any OpenAI-compatible SDK:

```bash
curl http://<your-gpu-host>:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $SGLANG_API_KEY" \
  -d '{
    "model": "Qwen/Qwen3-8B",
    "messages": [{"role": "user", "content": "Explain RadixAttention in two sentences."}],
    "max_tokens": 128
  }'
```

## Notes

- Keep API keys in environment variables rather than hardcoding them in scripts.
- Remember to destroy your rented GPU instance when finished so per-minute billing stops.
