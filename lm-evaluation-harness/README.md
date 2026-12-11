# Using CloudGPU with lm-evaluation-harness (EleutherAI `lm-eval`)

We're the CloudGPU team. This guide shows how to run [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) (`lm-eval`) benchmarks against CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or against a self-hosted vLLM server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Evaluate a Model via CloudGPU Model API (OpenAI-Compatible)

Install `lm-eval` with API support:

```bash
pip install -U "lm-eval[api]"
```

Export your CloudGPU API key as `OPENAI_API_KEY` (the environment variable read by `lm-eval`'s `local-chat-completions` backend) and run a benchmark:

```bash
export OPENAI_API_KEY="$CLOUDGPU_API_KEY"

lm_eval --model local-chat-completions \
  --tasks gsm8k \
  --model_args "model=<model-id-from-cloudgpu-api>,base_url=https://api.cloudgpu.app/v1/chat/completions,num_concurrent=4,max_retries=3" \
  --apply_chat_template \
  --limit 50
```

Replace `<model-id-from-cloudgpu-api>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).

## Option 2: Run Full Loglikelihood & Generation Benchmarks on a Rented GPU (vLLM)

Tasks that require loglikelihoods (such as MMLU, HellaSwag, or ARC) or custom quantization checkpoints are best run directly on a rented GPU:

1. Check required VRAM for your model, precision, context length, and batch concurrency with the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Deploy a [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) (see also [GPU Rental for LLM Inference](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=github&utm_medium=github&utm_campaign=v4)) on an available GPU (check live inventory at [/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4); billing is per minute, 1-minute minimum, and stops when destroyed — see [/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Run `lm_eval` directly with the `vllm` backend on the GPU instance:

```bash
pip install -U "lm-eval[vllm]"

lm_eval --model vllm \
  --model_args "pretrained=Qwen/Qwen3-32B,tensor_parallel_size=1,dtype=auto,gpu_memory_utilization=0.90" \
  --tasks mmlu \
  --batch_size auto
```

Or point `local-chat-completions` from your local machine to your running vLLM server:

```bash
export OPENAI_API_KEY="EMPTY"

lm_eval --model local-chat-completions \
  --tasks gsm8k \
  --model_args "model=Qwen/Qwen3-32B,base_url=http://<your-gpu-host>:8000/v1/chat/completions,num_concurrent=8" \
  --apply_chat_template
```

## Notes

- Destroy the GPU instance as soon as your evaluation finishes and results are downloaded; billing is per minute (1-minute minimum) and stops when destroyed.
- Check live GPU availability on [/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4) and current per-minute GPU / token rates on [/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4).
