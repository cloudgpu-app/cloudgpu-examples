# Benchmark vLLM Throughput & Latency on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

Before committing to a GPU tier for production inference, you can measure **TTFT (Time-to-First-Token)**, **TPOT (Time-Per-Output-Token)**, **ITL (Inter-Token Latency)**, and **output tokens/sec** directly on a rented GPU using vLLM's built-in `vllm bench` CLI.

---

## 1. Choosing a GPU to Benchmark

| Workload | Suggested GPUs to Compare |
| :--- | :--- |
| 7B – 8B (BF16 / FP8) | Single 24 GB (RTX 4090) vs 48 GB (L40S) |
| 14B – 32B (FP8 / AWQ) | Single 48 GB (L40S) vs 80 GB (H100) |
| 70B (FP8) | Single 80 GB (H100) vs 2× 48 GB (L40S, `-tp 2`) |

Check live GPU availability and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) or launch directly from [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see `/pricing`).

---

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "vllm>=0.7.2"
```

---

## 3. Start the vLLM Server

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 \
  --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90
```

---

## 4. Run an Online Serving Benchmark (`vllm bench serve`)

In a second terminal, send synthetic prompts matching your expected input/output lengths and request rate:

```bash
vllm bench serve \
  --backend vllm \
  --host 127.0.0.1 \
  --port 8000 \
  --model Qwen/Qwen2.5-7B-Instruct \
  --dataset-name random \
  --random-input-len 1024 \
  --random-output-len 256 \
  --num-prompts 100 \
  --request-rate 8 \
  --save-result \
  --result-filename bench_qwen25_7b.json
```

Key metrics printed at the end:
- **Output token throughput (tok/s)**: total decode capacity across concurrent users.
- **Mean / P99 TTFT (ms)**: responsiveness before the first streamed token arrives.
- **Mean / P99 TPOT & ITL (ms)**: smoothness of token streaming.

---

## 5. Run an Offline Throughput Benchmark (`vllm bench throughput`)

To measure peak batch throughput without HTTP overhead:

```bash
vllm bench throughput \
  --model Qwen/Qwen2.5-7B-Instruct \
  --input-len 512 \
  --output-len 256 \
  --num-prompts 200 \
  --gpu-memory-utilization 0.90
```

---

## Clean Up

Download `bench_qwen25_7b.json` if you want to keep the raw numbers, then destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
