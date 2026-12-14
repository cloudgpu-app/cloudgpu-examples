# SGLang Prefill-Decode (PD) Disaggregation on Rented GPUs

We're the CloudGPU team. This guide shows how to split Prefill and Decode workers in SGLang on a multi-GPU rented instance and route traffic through `sglang-router` so long-prompt prefills do not stall active decode streams.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## When PD disaggregation helps

In a unified serving worker, a long-context prefill batch can spike inter-token latency (ITL) for concurrent decode requests. Separating prefill and decode workers lets you tune each pool independently:
- **Prefill worker(s)**: Optimized for high compute throughput on long input prompts.
- **Decode worker(s)**: Optimized for steady, low-jitter token generation.

## 1. Install SGLang and `sglang-router`

```bash
pip install --upgrade "sglang[all]" sglang-router
```

## 2. Start a Prefill worker and a Decode worker

On a 2-GPU instance, pin GPU 0 to Prefill and GPU 1 to Decode (adjust `--disaggregation-transfer-backend` to match your interconnect, e.g. `mooncake` or `nixl` when installed):

```bash
CUDA_VISIBLE_DEVICES=0 python3 -m sglang.launch_server \
  --model-path <model-repo> \
  --disaggregation-mode prefill \
  --mem-fraction-static 0.85 \
  --host 127.0.0.1 \
  --port 30001 &

CUDA_VISIBLE_DEVICES=1 python3 -m sglang.launch_server \
  --model-path <model-repo> \
  --disaggregation-mode decode \
  --mem-fraction-static 0.85 \
  --host 127.0.0.1 \
  --port 30002 &
```

Wait until both workers return `200 OK` on `/health`:

```bash
curl -fsS http://127.0.0.1:30001/health && curl -fsS http://127.0.0.1:30002/health
```

## 3. Launch `sglang-router` in PD mode

```bash
python3 -m sglang_router.launch_router \
  --pd-disaggregation \
  --prefill http://127.0.0.1:30001 \
  --decode http://127.0.0.1:30002 \
  --host 0.0.0.0 \
  --port 30000
```

## 4. Send an OpenAI-compatible request

```bash
curl http://127.0.0.1:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<model-repo>",
    "messages": [
      {"role": "user", "content": "Summarize the tradeoff between unified serving and prefill-decode disaggregation."}
    ],
    "max_tokens": 200
  }'
```

## 5. Sizing the P:D ratio

- **Prompt-heavy workloads (RAG, long-document summarization)**: Allocate more GPUs to `--prefill`.
- **Generation-heavy workloads (reasoning traces, long code output)**: Allocate more GPUs to `--decode`.

## Cleanup

Destroy the instance when finished so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
