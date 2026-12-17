# Running SGLang with MTP Speculative Decoding on a Rented CloudGPU

We're the CloudGPU team. This guide shows how to run [SGLang](https://github.com/sgl-project/sglang) with Multi-Token Prediction (MTP) / NEXTN speculative decoding on a rented NVIDIA GPU for higher decode throughput on models that ship with MTP heads (such as DeepSeek-V3/R1 and Qwen3/Qwen4 MoE).

- GPU VRAM calculator (size weights + KV cache before renting): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)
- Rent GPUs (per-minute billing, 1-minute minimum, stops when destroyed): [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing: [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)

## 1. Size Your GPU First

Check your target model, quantization, and context window in the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4), leaving extra headroom (~5–10%) for speculative draft buffers and CUDA graphs.

## 2. Launch SGLang with MTP / NEXTN Speculative Decoding

```bash
python3 -m sglang.launch_server \
  --model-path <hf-model-with-mtp-head> \
  --host 0.0.0.0 \
  --port 30000 \
  --speculative-algorithm NEXTN \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --mem-fraction-static 0.84
```

- Start with `--speculative-num-steps 3` and `--speculative-num-draft-tokens 4`, then benchmark acceptance rate on your actual prompts.
- Keeping `--mem-fraction-static` around `0.82–0.85` prevents OOM during speculative verification and CUDA graph capture.

## 3. Verify the OpenAI-Compatible Endpoint

```bash
curl -s http://127.0.0.1:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<hf-model-with-mtp-head>",
    "messages": [{"role": "user", "content": "Explain MTP speculative decoding in two sentences."}],
    "max_tokens": 128
  }'
```

## Notes

- Instance local disks are erased when destroyed; persist any custom scripts or logs externally.
- Destroy the instance from the CloudGPU dashboard when finished so per-minute billing stops.
