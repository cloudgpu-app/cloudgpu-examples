# Multi-GPU Tensor Parallelism (TP=2 / TP=4 / TP=8) VRAM Splitting & Sizing Guide (2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Multi-GPU Guide](./MULTI-GPU-GUIDE.md) | [OOM Troubleshooting](./VRAM-OOM-TROUBLESHOOTING-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). When a model's weights + KV cache + runtime overhead exceed a single GPU's VRAM, **Tensor Parallelism (TP)** shards model weights and KV cache across `2×`, `4×`, or `8×` GPUs so each card holds `1/TP` of the weights and KV cache plus local runtime overhead.

All figures below come directly from our **300-row multi-GPU sizing matrix** (`open_llm_vram_multi_gpu.csv`, 32K context, concurrency = 1) using the reproducible formula: `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`.

---

## 1. Flagship Models: Exact TP=2 / TP=4 / TP=8 GPU Count Matrix (32K Context)

| Model | Precision | Total VRAM (GB) | RTX 4090 (24GB) | RTX 5090 (32GB) | L40S (48GB) | H100 (80GB) | H200 (141GB) | B200 (192GB) | Dedicated VRAM Page |
|---|---|---|---|---|---|---|---|---|---|
| **Llama 3.3 70B Instruct** | FP16 / BF16 | **159.26** | 8× | 8× | 4× | 2× | 2× | 1× | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B Instruct** | FP8 / INT8 | **85.13** | 4× | 4× | 2× | 2× | 1× | 1× | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B Instruct** | INT4 / AWQ | **48.06** | 4× | 2× | 2× | 1× | 1× | 1× | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | FP16 / BF16 | **500.38** | >8 | >8 | >8 | 8× | 4× | 4× | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | FP8 / INT8 | **253.62** | >8 | 8× | 8× | 4× | 2× | 2× | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | INT4 / AWQ | **130.25** | 8× | 8× | 4× | 2× | 1× | 1× | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 405B Instruct** | FP16 / BF16 | **867.25** | >8 | >8 | >8 | >8 | 8× | 8× | [llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 405B Instruct** | FP8 / INT8 | **442.00** | >8 | >8 | >8 | 8× | 4× | 4× | [llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 405B Instruct** | INT4 / AWQ | **229.38** | >8 | 8× | 8× | 4× | 2× | 2× | [llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MoE)** | FP16 / BF16 | **1,412.24** | >8 | >8 | >8 | >8 | >8 | 8× | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MoE)** | FP8 / INT8 | **707.69** | >8 | >8 | >8 | >8 | 8× | 4× | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MoE)** | INT4 / AWQ | **355.42** | >8 | >8 | 8× | 8× | 4× | 2× | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. Practical Tensor Parallelism Rules

1. **Always pick power-of-two TP sizes (`2`, `4`, `8`)**: Attention heads (and GQA KV heads) must divide evenly by `tensor_parallel_size`. Most 70B–671B open-weight models use 8 KV heads, making `TP=2`, `TP=4`, and `TP=8` clean divisors.
2. **Account for per-GPU overhead**: Sharding a `159.26 GB` model across `2× 80 GB` GPUs leaves very little headroom for concurrent requests; enable `--kv-cache-dtype fp8` when running near 90% aggregate VRAM.
3. **vLLM & SGLang Launch Examples**:
   ```bash
   # vLLM: Qwen3-235B-A22B FP8 on 4x H100 80GB (TP=4)
   vllm serve Qwen/Qwen3-235B-A22B-FP8 \
     --tensor-parallel-size 4 \
     --max-model-len 32768 \
     --kv-cache-dtype fp8

   # SGLang: DeepSeek-R1 FP8 on 8x H200 141GB (TP=8)
   python3 -m sglang.launch_server \
     --model-path deepseek-ai/DeepSeek-R1 \
     --tp 8 \
     --context-length 32768
   ```

---

## 3. Plan Your Multi-GPU Deployment

- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU Rental Tiers:** [RTX 4090 (24GB)](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090 (32GB)](https://cloudgpu.app/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S (48GB)](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 (80GB)](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 (141GB)](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 (192GB)](https://cloudgpu.app/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
