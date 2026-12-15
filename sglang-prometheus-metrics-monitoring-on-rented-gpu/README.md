# SGLang Prometheus Metrics & Monitoring on a Rented GPU

> Disclosure: We're the CloudGPU team. This guide uses [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)) as the reference rented GPU environment, and the commands work on any Linux GPU instance with CUDA and PyTorch.

Passing `--enable-metrics` to `sglang.launch_server` exposes a `/metrics` endpoint in Prometheus exposition format, letting you track KV-cache hit rate, queue depth, time-to-first-token (TTFT), and inter-token latency (ITL) in real time.

## 1. VRAM Planning

Metrics collection adds negligible VRAM overhead; size the GPU for your model weights and KV cache:

| Model size | Server config | Typical VRAM | Notes |
| --- | --- | --- | --- |
| 7B–8B LLM | BF16 + `--enable-metrics` | 16–24 GB | Track `sglang:cache_hit_rate` and `sglang:token_usage` |
| 14B–32B LLM | FP8 or BF16 + `--enable-metrics` | 24–80 GB | Watch `sglang:num_queue_reqs` to tune concurrency |
| 70B LLM | Multi-GPU TP + `--enable-metrics` | 2x–4x 80 GB | Combine with `nvidia_gpu_exporter` for GPU power/util |

Check current GPU options on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) or estimate memory budgets with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Start SGLang with `--enable-metrics`

```bash
tmux new -s sglang-metrics
source .venv/bin/activate

python3 -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-7B-Instruct \
  --dtype bfloat16 \
  --mem-fraction-static 0.88 \
  --enable-metrics \
  --port 30000
```

Verify the `/metrics` endpoint is live:

```bash
curl -s http://127.0.0.1:30000/metrics | grep "^sglang:" | head -n 20
```

## 3. Key SGLang Metrics to Watch

| Metric | What it tells you |
| --- | --- |
| `sglang:num_running_reqs` | Requests currently executing in the batch |
| `sglang:num_queue_reqs` | Requests waiting for KV cache capacity |
| `sglang:token_usage` | Fraction of allocated KV cache pool currently in use (`0.0–1.0`) |
| `sglang:cache_hit_rate` | RadixAttention prefix cache hit ratio |
| `sglang:time_to_first_token_seconds` | Histogram of TTFT latency |
| `sglang:inter_token_latency_seconds` | Histogram of per-token decode latency |

## 4. Minimal `prometheus.yml` Scrape Config

```yaml
global:
  scrape_interval: 5s

scrape_configs:
  - job_name: "sglang"
    static_configs:
      - targets: ["127.0.0.1:30000"]
```

Forward port `9090` (Prometheus) or `3000` (Grafana) over SSH to inspect dashboards from your local browser without exposing ports publicly:

```bash
ssh -N -L 9090:127.0.0.1:9090 -p <SSH_PORT> root@<INSTANCE_IP>
```

## 5. Common Pitfalls

- **404 on `/metrics`**: Confirm `--enable-metrics` was passed to `sglang.launch_server` (it is off by default).
- **High `sglang:num_queue_reqs` with low `sglang:token_usage`**: Check `--max-running-requests` or CPU tokenization overhead.
- **Exposing `/metrics` on `0.0.0.0`**: Keep `--host 127.0.0.1` and tunnel via SSH unless you put authentication in front of the scrape endpoint.

## 6. Clean Up

Once your load test or monitoring session finishes, destroy the rented GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
