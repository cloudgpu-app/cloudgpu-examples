# Serve 70B+ LLMs with vLLM Multi-GPU Tensor Parallelism on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

When a model's weights and KV cache exceed a single GPU's VRAM, **Tensor Parallelism (`--tensor-parallel-size`)** shards each layer across multiple GPUs on the same node so they decode together as one logical accelerator. This guide covers launching and tuning multi-GPU vLLM serving on a rented multi-GPU instance.

---

## 1. Multi-GPU Sizing Guidelines

| Model | Precision | Suggested Multi-GPU Configuration |
| :--- | :---: | :--- |
| 70B – 72B | BF16 / FP16 (~140 GB weights) | 2× 80 GB (H100) or 4× 48 GB (L40S) GPUs |
| 70B – 72B | FP8 (~70 GB weights) | 2× 48 GB (L40S) or 2× 80 GB (H100) GPUs |
| 120B+ / MoE (e.g., Qwen2.5-72B + long context) | FP8 / BF16 | 4× 80 GB (H100) GPUs |

Check live multi-GPU availability and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) or launch directly from [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see `/pricing`).

---

## 2. Environment Setup & GPU Verification

```bash
nvidia-smi -L
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "vllm>=0.6.4"
```

---

## 3. Launch vLLM with Tensor Parallelism

Example for a 2-GPU instance (`--tensor-parallel-size 2`):

```bash
vllm serve neuralmagic/Meta-Llama-3.1-70B-Instruct-FP8 \
  --tensor-parallel-size 2 \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90
```

For a 4-GPU instance serving BF16 70B:

```bash
vllm serve Qwen/Qwen2.5-72B-Instruct \
  --tensor-parallel-size 4 \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90
```

---

## 4. Test the Endpoint

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "neuralmagic/Meta-Llama-3.1-70B-Instruct-FP8",
    "messages": [
      {"role": "user", "content": "Explain tensor parallelism vs pipeline parallelism in 3 bullet points."}
    ],
    "max_tokens": 200,
    "temperature": 0.2
  }'
```

---

## 5. Quick Troubleshooting

- **NCCL hang or P2P error on PCIe-only nodes**: Export `NCCL_P2P_DISABLE=1` and `NCCL_IB_DISABLE=1` before launching `vllm serve` if peer-to-peer DMA is not supported across your PCIe switches.
- **Attention head divisibility**: `--tensor-parallel-size` must evenly divide the model's `num_key_value_heads` (for example, 8 KV heads supports TP=1, 2, 4, or 8 — not TP=3 or TP=6).
- **Multiprocessing init warning**: Set `VLLM_WORKER_MULTIPROC_METHOD=spawn` if workers fail to initialize CUDA contexts under `fork`.

---

## Clean Up

When you finish benchmarking or serving, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
