# vLLM Expert Parallelism for MoE Models on a Multi-GPU Rented Instance

> Disclosure: We're the CloudGPU team. This guide uses [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)) as the reference rented GPU environment, and the commands work on any multi-GPU Linux instance with CUDA and PyTorch.

Mixture-of-Experts (MoE) checkpoints keep every expert's weights in VRAM even though only a small subset activates per token. Combining **Data Parallelism** with **Expert Parallelism (`--enable-expert-parallel`)** in vLLM shards experts across GPUs while keeping attention layers replicated, improving throughput on multi-GPU instances.

## 1. VRAM Planning

| MoE checkpoint | Serving layout | Typical VRAM | Notes |
| --- | --- | --- | --- |
| 30B–50B total MoE (e.g. Qwen3-30B-A3B, Mixtral-8x7B) | BF16 or FP8, `--data-parallel-size 2 --enable-expert-parallel` | 2x 24–48 GB | All experts sit in VRAM; check total parameter count, not active params |
| 100B–235B total MoE (e.g. Qwen3-235B-A22B) | FP8, `--tensor-parallel-size 4 --enable-expert-parallel` | 4x 80 GB | Combine TP + EP when single-replica weights exceed 1 GPU |
| 671B total MoE (e.g. DeepSeek-R1 / V3) | FP8, `--tensor-parallel-size 8 --enable-expert-parallel` | 8x 80–141 GB | Requires 8-GPU node with high-speed interconnect |

Check current multi-GPU options on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) or estimate total MoE VRAM (all experts included) with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install vllm
```

Verify available GPUs and NCCL:

```bash
nvidia-smi --list-gpus
python3 -c "import torch; print('GPUs:', torch.cuda.device_count(), 'NCCL:', torch.distributed.is_nccl_available())"
```

## 3. Launch vLLM with `--enable-expert-parallel`

Run inside `tmux` so an SSH disconnect does not stop the server:

```bash
tmux new -s vllm-ep
source .venv/bin/activate

vllm serve Qwen/Qwen3-30B-A3B \
  --served-model-name qwen3-30b-a3b \
  --dtype bfloat16 \
  --data-parallel-size 2 \
  --enable-expert-parallel \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --port 8000
```

## 4. Smoke-Test the Endpoint

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-30b-a3b",
    "messages": [{"role": "user", "content": "Explain why MoE VRAM depends on total experts rather than active parameters in two sentences."}],
    "max_tokens": 96
  }'
```

## 5. Common Pitfalls

- **Sizing VRAM by active parameters**: A 30B-A3B MoE model still requires VRAM for all 30B parameters (~60 GB in BF16, ~30 GB in FP8), not just the 3B active parameters.
- **EP with `DP=1, TP=1`**: `--enable-expert-parallel` requires at least 2 GPUs (`data_parallel_size * tensor_parallel_size >= 2`).
- **PCIe-only multi-GPU stalls**: If `nvidia-smi topo -m` shows no NVLink and all-to-all dispatch slows down, benchmark `--tensor-parallel-size 2` vs. `--data-parallel-size 2 --enable-expert-parallel` on your exact prompt length before committing.

## 6. Clean Up

Once your benchmark or serving test finishes, destroy the rented GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
