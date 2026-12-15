# EvalPlus (HumanEval+ & MBPP+) Code Benchmarking on a Rented GPU

> Disclosure: We're the CloudGPU team. This guide uses [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)) as the reference rented GPU environment, and the commands work on any single-GPU Linux instance with CUDA and PyTorch.

`evalplus` evaluates code-generation models on **HumanEval+** and **MBPP+** with 80x more edge-case tests than the original benchmarks. Running `evalplus` directly against a vLLM backend on a rented GPU lets you score a base or fine-tuned coding checkpoint in one reproducible pass.

## 1. VRAM Planning

| Model size | Serving backend (`evalplus` + vLLM) | Typical VRAM | Notes |
| --- | --- | --- | --- |
| 7B–8B coding LLM | BF16 (`--backend vllm`) | 16–24 GB | Greedy (`--greedy`) pass@1 finishes quickly on a single GPU |
| 14B–32B coding LLM | BF16 or FP8/AWQ (`--backend vllm`) | 24–80 GB | Use `--tp 2` on 2x GPUs if BF16 weights exceed single-GPU VRAM |
| 32B+ coding LLM | Multi-GPU TP (`--tp 2` or `--tp 4`) | 2x–4x 48–80 GB | Keep `--bs 1` or `--greedy` to avoid KV-cache spikes |

Check current GPU options on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) or estimate memory budgets with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "evalplus[vllm]"
```

Verify CUDA visibility and the `evalplus.evaluate` CLI:

```bash
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
evalplus.evaluate --help | head -n 5
```

## 3. Run HumanEval+ and MBPP+ with vLLM

Run inside `tmux` so an SSH disconnect does not interrupt the evaluation:

```bash
tmux new -s evalplus
source .venv/bin/activate

# HumanEval+ (greedy pass@1)
evalplus.evaluate \
  --model Qwen/Qwen2.5-Coder-7B-Instruct \
  --dataset humaneval \
  --backend vllm \
  --greedy

# MBPP+ (greedy pass@1)
evalplus.evaluate \
  --model Qwen/Qwen2.5-Coder-7B-Instruct \
  --dataset mbpp \
  --backend vllm \
  --greedy
```

To benchmark a local fine-tuned or merged checkpoint instead of a Hub repo, pass `--model ./exports/my-coder-7b-merged`.

## 4. Inspect Results

`evalplus.evaluate` writes generated samples and test-execution summaries under `evalplus_results/humaneval/` and `evalplus_results/mbpp/`. Print the final base vs. plus pass@1 summary:

```bash
ls -lh evalplus_results/humaneval/ evalplus_results/mbpp/
```

Download the JSONL outputs before destroying the instance if you want to compare runs locally:

```bash
scp -r -P <SSH_PORT> root@<INSTANCE_IP>:~/evalplus_results ./evalplus_results
```

## 5. Common Pitfalls

- **Untrusted code execution**: `evalplus` executes model-generated Python code against unit tests. Always run it inside an isolated container or ephemeral rented GPU instance rather than a machine holding sensitive credentials.
- **vLLM OOM on 24 GB GPUs**: If a 7B–14B model OOMs during vLLM initialization, pass `--force_base_prompt` only for base models, or serve the model separately with `vllm serve ... --max-model-len 4096 --gpu-memory-utilization 0.85` and point `evalplus.evaluate` at it with `--backend openai --base_url http://localhost:8000/v1`.
- **Comparing base vs. instruct models**: Keep `--greedy` and the same prompt format across every checkpoint in your comparison table.

## 6. Clean Up

Once your `evalplus_results/` files are downloaded and verified, destroy the rented GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
