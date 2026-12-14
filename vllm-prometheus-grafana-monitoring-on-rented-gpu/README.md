# Monitor vLLM with Prometheus & Grafana on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

vLLM exposes real-time Prometheus metrics at `/metrics` out of the box. Tracking KV cache saturation, queue depth, and TTFT/TPOT percentiles helps you right-size GPU selection and concurrency limits on a rented GPU.

---

## 1. Key vLLM Metrics to Watch

| Metric | What It Measures |
| :--- | :--- |
| `vllm:gpu_cache_usage_perc` | Fraction of GPU KV cache blocks currently in use (watch for sustained `> 0.90`) |
| `vllm:num_requests_running` / `vllm:num_requests_waiting` | Active vs queued requests |
| `vllm:time_to_first_token_seconds` | Histogram of TTFT (responsiveness) |
| `vllm:time_per_output_token_seconds` | Histogram of TPOT (streaming smoothness) |
| `vllm:gpu_prefix_cache_hit_rate` | Prefix cache hit ratio when `--enable-prefix-caching` is enabled |

Check live GPU availability and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) or launch directly from [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see `/pricing`).

---

## 2. Launch vLLM and Verify `/metrics`

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90
```

Verify metrics are exposed:

```bash
curl -s http://127.0.0.1:8000/metrics | grep -E "vllm:(num_requests|gpu_cache_usage)" | head -n 10
```

---

## 3. Minimal Prometheus Scrape Config (`prometheus.yml`)

```yaml
global:
  scrape_interval: 5s

scrape_configs:
  - job_name: "vllm"
    static_configs:
      - targets: ["host.docker.internal:8000"]
```

Start Prometheus locally on the instance (or forward port `8000` over SSH to your local Prometheus/Grafana stack):

```bash
docker run --rm -p 9090:9090 \
  --add-host=host.docker.internal:host-gateway \
  -v "$(pwd)/prometheus.yml:/etc/prometheus/prometheus.yml:ro" \
  prom/prometheus
```

---

## 4. Useful PromQL Queries

- **P95 Time-to-First-Token (seconds)**:
  ```promql
  histogram_quantile(0.95, sum(rate(vllm:time_to_first_token_seconds_bucket[1m])) by (le))
  ```
- **Output tokens per second**:
  ```promql
  rate(vllm:generation_tokens_total[1m])
  ```
- **KV cache utilization (%)**:
  ```promql
  vllm:gpu_cache_usage_perc * 100
  ```

---

## Clean Up

When your load test or monitoring session finishes, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
