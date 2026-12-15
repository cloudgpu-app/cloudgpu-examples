# Lighteval + vLLM Benchmark Suite on a Rented GPU

> Disclosure: We're the CloudGPU team. This guide uses [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)) as the reference rented GPU environment, and the commands work on any single-GPU or multi-GPU Linux instance with CUDA and PyTorch.

`lighteval` evaluates LLMs on reasoning, math, and knowledge benchmarks (such as `gsm8k`, `math_500`, `gpqa:diamond`, and `mmlu_pro`) with native vLLM acceleration, making it easy to verify a fine-tuned or quantized checkpoint before shipping it.

## 1. VRAM Planning

| Model size | Evaluation backend (`lighteval vllm`) | Typical VRAM | Notes |
| --- | --- | --- | --- |
| 7B–8B LLM | BF16 (`dtype=bfloat16`, `gpu_memory_utilization=0.88`) | 16–24 GB | Cap `max_model_length=8192` for reasoning tasks |
| 14B–32B LLM | BF16 or FP8/AWQ | 24–80 GB | Use `tensor_parallel_size=2` on 2x GPUs if BF16 exceeds 1 GPU |
| 70B LLM | Multi-GPU TP (`tensor_parallel_size=4`) | 4x 48–80 GB | Run inside `tmux` and save per-sample details with `--save-details` |

Check current GPU options on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) or estimate memory budgets with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "lighteval[vllm,math]"
```

Verify CUDA visibility and the `lighteval` CLI:

```bash
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
lighteval --help | head -n 5
```

## 3. Run Benchmarks with vLLM Backend

Launch inside `tmux` so an SSH disconnect does not interrupt the evaluation:

```bash
tmux new -s lighteval
source .venv/bin/activate

MODEL_ARGS="model_name=Qwen/Qwen2.5-7B-Instruct,dtype=bfloat16,max_model_length=8192,gpu_memory_utilization=0.88,generation_parameters={max_new_tokens:2048,temperature:0.0}"

lighteval vllm "$MODEL_ARGS" \
  "lighteval|gsm8k|0|0,lighteval|math_500|0|0" \
  --use-chat-template \
  --output-dir ./eval_results \
  --save-details
```

To evaluate a local merged or quantized checkpoint, replace `model_name=Qwen/Qwen2.5-7B-Instruct` with `model_name=./exports/my-model-merged`.

## 4. Inspect and Download Results

`lighteval` writes structured JSON summaries and per-sample predictions under `./eval_results/`:

```bash
find ./eval_results -maxdepth 3 -name "*.json"
```

Copy the JSON reports off the instance before destroying it:

```bash
scp -r -P <SSH_PORT> root@<INSTANCE_IP>:~/eval_results ./lighteval_results
```

## 5. Common Pitfalls

- **Missing `--use-chat-template` on instruct models**: Instruct-tuned checkpoints drop sharply on `math_500` and `gsm8k` if evaluated without `--use-chat-template`.
- **Truncated chain-of-thought answers**: Reasoning models often need `max_new_tokens:4096` or `8192` so the final boxed answer is not cut off before the parser sees it.
- **vLLM OOM on 24 GB GPUs**: Lower `max_model_length` to `4096` and `gpu_memory_utilization` to `0.85`, or evaluate an FP8/AWQ checkpoint.

## 6. Clean Up

Once your `./eval_results` reports are downloaded and verified, destroy the rented GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
