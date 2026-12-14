# Offload & Resume Models with vLLM Sleep Mode on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

**vLLM Sleep Mode (`--enable-sleep-mode`)** lets you release GPU VRAM from a running vLLM server on demand via HTTP (`/sleep` and `/wake_up`), so you can run another GPU job (such as ComfyUI, diffusion, or evaluation) on the same rented GPU and resume LLM serving without reloading weights from scratch.

---

## 1. GPU & Host RAM Considerations

- **Level 1 sleep (`level=1`)**: Offloads model weights to host CPU RAM and discards KV cache. Ensure your instance has enough host RAM to hold the model weights.
- **Level 2 sleep (`level=2`)**: Discards both model weights and KV cache (minimal CPU RAM usage); waking up reloads weights cleanly.

| Model Size | Precision | Suggested GPU |
| :--- | :---: | :--- |
| 7B – 8B | BF16 / FP8 | Single 24 GB GPU (e.g., RTX 4090) |
| 14B – 32B | FP8 / AWQ | Single 48 GB (L40S) or 80 GB (H100) GPU |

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

## 3. Launch vLLM with Sleep Mode Enabled

Sleep endpoints are gated behind `VLLM_SERVER_DEV_MODE=1` and `--enable-sleep-mode`:

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen2.5-7B-Instruct \
  --enable-sleep-mode \
  --host 127.0.0.1 \
  --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85
```

> Keep `--host 127.0.0.1` (or put an authenticated reverse proxy in front) when `VLLM_SERVER_DEV_MODE=1` is enabled so external traffic cannot trigger `/sleep` or `/wake_up`.

---

## 4. Sleep, Verify Freed VRAM, and Wake Up

Put the server to sleep (offload weights to CPU RAM, free KV cache):

```bash
curl -X POST "http://127.0.0.1:8000/sleep?level=1"
```

Confirm GPU memory is released:

```bash
nvidia-smi --query-gpu=memory.used,memory.free --format=csv
```

Check sleep status:

```bash
curl http://127.0.0.1:8000/is_sleeping
```

Wake the server back up when your other GPU task finishes:

```bash
curl -X POST "http://127.0.0.1:8000/wake_up"
```

---

## 5. Quick Troubleshooting

- **`404 Not Found` on `/sleep`**: Confirm `VLLM_SERVER_DEV_MODE=1` is exported in the same command that starts `vllm serve`.
- **Host OOM on `level=1`**: Use `level=2` if host RAM is smaller than the model's weight footprint.

---

## Clean Up

When you finish your workflow, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
