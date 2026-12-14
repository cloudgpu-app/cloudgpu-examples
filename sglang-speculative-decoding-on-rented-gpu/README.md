# SGLang Speculative Decoding (EAGLE / EAGLE-2 / EAGLE-3) on a Rented GPU

We're the CloudGPU team. This guide shows how to launch an SGLang server with EAGLE speculative decoding on a rented GPU instance, verify acceptance-length metrics, and call the OpenAI-compatible API.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## When speculative decoding helps

Speculative decoding pairs a target model with a lightweight draft head (such as EAGLE, EAGLE-2, or EAGLE-3) that proposes multiple candidate tokens per forward pass. The target model verifies them in parallel in a single step.

- **Low-to-medium concurrency**: Reduces inter-token latency (ITL) when GPU compute is under-utilized and decode is memory-bandwidth bound.
- **High concurrency**: Diminishing returns once batch size saturates compute; always benchmark with your real traffic concurrency before enabling in production.

## 1. Install SGLang

```bash
pip install --upgrade "sglang[all]"
```

## 2. Launch SGLang with EAGLE speculative decoding

Replace `<target-model-repo>` and `<eagle-draft-repo>` with a compatible target checkpoint and its matching EAGLE draft checkpoint from Hugging Face (check the model card for matching vocabulary and hidden size).

```bash
python3 -m sglang.launch_server \
  --model-path <target-model-repo> \
  --speculative-algorithm EAGLE \
  --speculative-draft-model-path <eagle-draft-repo> \
  --speculative-num-steps 5 \
  --speculative-eagle-topk 8 \
  --speculative-num-draft-tokens 32 \
  --mem-fraction-static 0.85 \
  --host 0.0.0.0 \
  --port 30000
```

For EAGLE-3 checkpoints, set `--speculative-algorithm EAGLE3`:

```bash
python3 -m sglang.launch_server \
  --model-path <target-model-repo> \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path <eagle3-draft-repo> \
  --speculative-num-steps 5 \
  --speculative-eagle-topk 8 \
  --speculative-num-draft-tokens 32 \
  --mem-fraction-static 0.85 \
  --host 0.0.0.0 \
  --port 30000
```

### Key tuning flags

| Flag | Purpose |
| --- | --- |
| `--speculative-algorithm` | `EAGLE` or `EAGLE3` (must match the draft checkpoint architecture) |
| `--speculative-num-steps` | Depth of the draft tree per verification step (typically `3`–`6`) |
| `--speculative-eagle-topk` | Branching factor per draft step (typically `4`–`8`) |
| `--speculative-num-draft-tokens` | Total candidate tokens verified per target forward pass |
| `--mem-fraction-static` | Reserve headroom for both target KV cache and draft weights |

## 3. Send a test request (OpenAI-compatible)

```bash
curl http://127.0.0.1:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<target-model-repo>",
    "messages": [
      {"role": "user", "content": "Write a concise Python function to merge two sorted lists."}
    ],
    "temperature": 0.0,
    "max_tokens": 256
  }'
```

## 4. Check acceptance length and throughput

SGLang logs speculative decoding statistics (including average accepted tokens per step) in server stdout and exposes Prometheus metrics when started with `--enable-metrics`:

```bash
curl -s http://127.0.0.1:30000/metrics | grep -E "sglang:(spec|gen_throughput|time_per_output_token)"
```

Look for:
- **Acceptance length > 2.5**: Generally indicates strong speedup at low concurrency.
- **Acceptance length near 1.0**: Draft and target distributions diverge on your workload; lower `--speculative-num-draft-tokens` or disable speculative decoding for that workload.

## 5. Multi-GPU tensor parallelism

If the target model requires multiple GPUs, add `--tp <num-gpus>` (for example `--tp 2` or `--tp 4`) and keep the same speculative flags.

## Cleanup

Destroy the instance when finished so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
