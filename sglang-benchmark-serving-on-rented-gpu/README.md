# SGLang Serving Throughput & Latency Benchmarking on a Rented GPU

> Disclosure: We're the CloudGPU team. This guide uses [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)) as the reference rented GPU environment, and the commands work on any single-GPU or multi-GPU Linux instance with CUDA and PyTorch.

Before sizing GPUs for production traffic, run SGLang's built-in `sglang.bench_serving` load generator against a live `sglang.launch_server` instance to measure **time-to-first-token (TTFT)**, **inter-token latency (ITL)**, and **output tokens/sec** at realistic concurrency levels.

## 1. VRAM Planning

| Model size | Server config | Typical VRAM | Notes |
| --- | --- | --- | --- |
| 7B–8B LLM | BF16 (`--mem-fraction-static 0.88`) | 16–24 GB | High concurrency headroom for 1K–4K prompts |
| 14B–32B LLM | FP8 or BF16 (`--tp 1` / `--tp 2`) | 24–80 GB | Test both `--request-rate 1` (low latency) and `inf` (peak throughput) |
| 70B LLM | Multi-GPU TP (`--tp 2` or `--tp 4`) | 2x–4x 80 GB | Compare TP=2 FP8 vs. TP=4 BF16 on your target prompt length |

Check current GPU options on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) or estimate memory budgets with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "sglang[all]"
```

Verify CUDA visibility:

```bash
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Start the SGLang Server

Launch the server in `tmux` so it stays up across shells:

```bash
tmux new -s sglang-srv
source .venv/bin/activate

python3 -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-7B-Instruct \
  --dtype bfloat16 \
  --mem-fraction-static 0.88 \
  --port 30000
```

Wait until `curl -s http://127.0.0.1:30000/health` returns `200`.

## 4. Run `sglang.bench_serving`

In a second terminal, run a synthetic random-length benchmark (512 input tokens, 256 output tokens) at two request rates to capture both interactive latency and saturation throughput:

```bash
source .venv/bin/activate

# 1. Interactive load (2 requests/sec)
python3 -m sglang.bench_serving \
  --backend sglang \
  --host 127.0.0.1 \
  --port 30000 \
  --dataset-name random \
  --random-input-len 512 \
  --random-output-len 256 \
  --num-prompts 100 \
  --request-rate 2 \
  --output-file bench_rate2.jsonl

# 2. Peak throughput (unlimited request rate, bounded by max concurrency)
python3 -m sglang.bench_serving \
  --backend sglang \
  --host 127.0.0.1 \
  --port 30000 \
  --dataset-name random \
  --random-input-len 512 \
  --random-output-len 256 \
  --num-prompts 200 \
  --max-concurrency 32 \
  --output-file bench_c32.jsonl
```

Key metrics printed at the end of each run:
- `Median TTFT (ms)` / `P99 TTFT (ms)`
- `Median ITL (ms)` / `P99 ITL (ms)`
- `Output token throughput (tok/s)`

## 5. Common Pitfalls

- **Cold-start skew on the first run**: SGLang compiles CUDA graphs on startup and warms up on initial requests. Run a short 10-prompt warm-up before recording numbers.
- **RadixAttention cache inflation on identical prompts**: Use `--dataset-name random` when measuring uncached prefill, or `--dataset-name generated-shared-prefix` when intentionally benchmarking shared system prompts.
- **OOM at high concurrency**: Lower `--mem-fraction-static` (for example `0.85`) or cap `--max-concurrency` to match your target SLA.

## 6. Clean Up

Once your `bench_*.jsonl` files are saved locally, destroy the rented GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
