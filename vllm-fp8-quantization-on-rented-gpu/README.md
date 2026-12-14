# Run FP8-Quantized LLMs with vLLM on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

FP8 (8-bit floating point) cuts LLM weight memory roughly in half compared to BF16/FP16 while preserving near-BF16 accuracy on GPUs with native FP8 Tensor Cores (Ada Lovelace and Hopper architectures, such as RTX 4090, L40S, and H100). This guide covers serving both pre-quantized FP8 checkpoints and online dynamic FP8 quantization with vLLM on a rented GPU.

---

## 1. GPU & VRAM Requirements

Native FP8 compute (`W8A8` via `torch._scaled_mm` / CUTLASS / Marlin) requires **compute capability >= 8.9** (Ada Lovelace: RTX 4090, L40S; Hopper: H100). Older architectures (e.g. A100, sm_80) fall back to weight-only dequantization (`W8A16` via Marlin), which still saves VRAM but does not use native FP8 Tensor Cores.

| Model Size | BF16 Weights | FP8 Weights | Suggested GPU (with KV cache headroom) |
| :--- | :---: | :---: | :--- |
| 8B | ~16 GB | ~8–9 GB | Single 24 GB GPU (e.g., RTX 4090) |
| 14B – 32B | ~28–64 GB | ~14–32 GB | Single 48 GB (L40S) or 80 GB (H100) GPU |
| 70B | ~140 GB | ~70 GB | Single 80 GB GPU (H100) or 2× 48 GB GPUs (`-tp 2`) |

Check live GPU availability and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) or launch directly from [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see `/pricing`).

---

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "vllm>=0.6.4"
```

Verify your GPU compute capability is `>= 8.9`:

```bash
python3 -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
```

---

## 3. Option A: Serve a Pre-Quantized FP8 Checkpoint (Recommended)

Pre-quantized FP8 checkpoints (such as `RedHatAI/*-FP8` or `neuralmagic/*-FP8`) include calibrated activation scales and load directly without extra quantization overhead:

```bash
vllm serve neuralmagic/Meta-Llama-3.1-8B-Instruct-FP8 \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90
```

vLLM automatically detects the `quantization_config` in `config.json`.

---

## 4. Option B: Online Dynamic FP8 Quantization (Any BF16 Model)

If no pre-quantized FP8 checkpoint exists for your model, vLLM can quantize BF16 weights to FP8 on the fly at load time:

```bash
vllm serve Qwen/Qwen2.5-14B-Instruct \
  --quantization fp8 \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90
```

---

## 5. Enable FP8 KV Cache for Higher Concurrency

On Ada Lovelace and Hopper GPUs, you can also quantize the KV cache to FP8 (`e4m3`) to roughly double the concurrent batch / context capacity:

```bash
vllm serve neuralmagic/Meta-Llama-3.1-8B-Instruct-FP8 \
  --kv-cache-dtype fp8 \
  --calculate-kv-scales \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90
```

> `--calculate-kv-scales` computes dynamic KV cache scaling factors when the checkpoint does not ship calibrated KV scales.

---

## 6. Test the Endpoint

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "neuralmagic/Meta-Llama-3.1-8B-Instruct-FP8",
    "messages": [{"role": "user", "content": "Explain FP8 E4M3 vs E5M2 in three bullet points."}],
    "max_tokens": 256,
    "temperature": 0.2
  }'
```

---

## 7. Quick Troubleshooting

- **OOM during warmup / CUDA graph capture**: Lower `--gpu-memory-utilization` from `0.90` to `0.85` or cap `--max-model-len` to what your workload actually needs.
- **Slower than expected on Ampere (sm_80)**: Ampere lacks native FP8 Tensor Cores; vLLM uses Marlin W8A16 weight-only kernels, which helps memory-bound small-batch decode but won't accelerate compute-bound large-batch prefill the way sm_89/sm_90 does.
- **Multi-GPU 70B FP8**: Add `--tensor-parallel-size 2` on a 2× 48 GB instance to leave generous KV cache headroom for long contexts.

---

## Clean Up

When you finish benchmarking or serving, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
