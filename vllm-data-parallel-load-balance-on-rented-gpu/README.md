# vLLM Multi-GPU Data Parallel Serving on a Rented GPU

> Disclosure: We're the CloudGPU team. This guide uses [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)) as the reference rented GPU environment, and the commands work on any multi-GPU Linux instance with CUDA and PyTorch.

When a model already fits on a single GPU (for example a 7B–14B model on 24–48 GB VRAM), **Data Parallelism (`--data-parallel-size N`)** scales aggregate throughput almost linearly without the all-reduce communication overhead of Tensor Parallelism (`--tensor-parallel-size N`).

## 1. Tensor Parallel vs. Data Parallel

| Setup | Best fit | Typical multi-GPU layout | Notes |
| --- | --- | --- | --- |
| `--data-parallel-size 2` (`--tensor-parallel-size 1`) | 7B–14B LLM that fits on 1 GPU | 2x 24–48 GB GPUs | Each GPU holds a full replica; near-2x throughput under concurrent load |
| `--data-parallel-size 4` (`--tensor-parallel-size 1`) | High-concurrency batch / API traffic | 4x 24–48 GB GPUs | Avoids inter-GPU collective sync on every layer |
| `--data-parallel-size 2 --tensor-parallel-size 2` | 32B–70B LLM needing 2 GPUs per replica | 4x 48–80 GB GPUs | Combines TP for VRAM capacity with DP for request throughput |

Check current multi-GPU options on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) or estimate memory budgets with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install vllm
```

Verify available GPUs:

```bash
nvidia-smi --list-gpus
```

## 3. Launch vLLM with Built-In Data Parallelism

Start `vllm serve` inside `tmux` with `--data-parallel-size` matching your GPU count (for example `2` on a 2-GPU instance):

```bash
tmux new -s vllm-dp
source .venv/bin/activate

vllm serve Qwen/Qwen2.5-7B-Instruct \
  --served-model-name qwen25-7b \
  --dtype bfloat16 \
  --data-parallel-size 2 \
  --tensor-parallel-size 1 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --port 8000
```

vLLM exposes a single OpenAI-compatible HTTP endpoint on port `8000` and distributes incoming requests across all DP replicas automatically.

## 4. Verify Concurrent Load Across All GPUs

Send parallel requests from a second shell while watching `nvidia-smi`:

```bash
python3 - <<'PY'
import concurrent.futures, json, urllib.request

def call(i):
    body = json.dumps({
        "model": "qwen25-7b",
        "messages": [{"role": "user", "content": f"Request {i}: list three benefits of data parallelism."}],
        "max_tokens": 64,
    }).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:8000/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())["usage"]["completion_tokens"]

with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
    tokens = list(ex.map(call, range(16)))

print("Completed 16 concurrent requests, total completion tokens:", sum(tokens))
PY
```

## 5. Common Pitfalls

- **Using TP when DP fits**: For a 7B–8B model on 2x PCIe GPUs without NVLink, `--data-parallel-size 2` avoids PCIe all-reduce bottlenecks and delivers higher aggregate tok/s than `--tensor-parallel-size 2`.
- **Prefix cache misses across replicas**: Because each DP replica keeps its own KV cache, sticky routing (or higher concurrency per shared prefix) improves cache hit rates.
- **`DP * TP` exceeds GPU count**: Ensure `data_parallel_size * tensor_parallel_size <= number of visible GPUs`.

## 6. Clean Up

Once your benchmark or batch job finishes, destroy the rented GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
