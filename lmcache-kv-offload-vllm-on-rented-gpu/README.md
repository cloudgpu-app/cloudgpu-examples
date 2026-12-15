# LMCache + vLLM KV-Cache Offloading on a Rented GPU

> Disclosure: We're the CloudGPU team. This guide uses [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)) as the reference rented GPU environment, and the commands work on any Linux GPU instance with CUDA and PyTorch.

When serving multi-turn agents or long-context RAG workloads, vLLM's built-in GPU prefix cache evicts older KV blocks once VRAM fills up. Pairing vLLM with **LMCache** offloads reusable KV chunks to host CPU RAM so repeated system prompts and retrieved documents avoid full prefill recomputation.

## 1. VRAM & Host RAM Planning

| Model size & workload | Serving config | Typical VRAM + RAM | Notes |
| --- | --- | --- | --- |
| 7B–8B LLM (16K–32K RAG) | vLLM BF16 + LMCache CPU offload (16 GB CPU budget) | 24 GB VRAM, 32–48 GB RAM | Keeps dozens of long document prefixes warm in host RAM |
| 14B–32B LLM (32K multi-turn) | vLLM FP8/AWQ + LMCache CPU offload (32 GB CPU budget) | 48 GB VRAM, 64 GB+ RAM | Cuts time-to-first-token on cache hits across sessions |
| 70B LLM (multi-GPU TP) | vLLM TP=2–4 + LMCache CPU offload | 2x–4x 80 GB VRAM, 128 GB+ RAM | Set `max_local_cpu_size` per worker to avoid host OOM |

Check current GPU options on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) or estimate memory budgets with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install vllm lmcache
```

Verify CUDA visibility and package versions:

```bash
python3 -c "import torch, vllm, lmcache; print('torch:', torch.__version__, 'vllm:', vllm.__version__, 'cuda:', torch.cuda.is_available())"
```

## 3. LMCache Configuration (`lmcache_config.yaml`)

Create `lmcache_config.yaml` to enable local CPU RAM offloading with a bounded memory cap:

```yaml
chunk_size: 256
local_cpu: true
max_local_cpu_size: 16.0  # GB of host RAM reserved for offloaded KV blocks
```

## 4. Launch vLLM with LMCache Connector

Start vLLM inside `tmux` with `--kv-transfer-config` pointing to `LMCacheConnectorV1`:

```bash
tmux new -s vllm-lmcache
source .venv/bin/activate

export LMCACHE_CONFIG_FILE=./lmcache_config.yaml
export LMCACHE_USE_EXPERIMENTAL=True

vllm serve Qwen/Qwen2.5-7B-Instruct \
  --served-model-name qwen25-7b \
  --dtype bfloat16 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.88 \
  --enable-prefix-caching \
  --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}' \
  --port 8000
```

## 5. Verify Prefix Cache Hit Latency

Send two requests sharing the same long document prefix and compare wall-clock latency:

```bash
python3 - <<'PY'
import time, urllib.request, json

doc = ("Section: GPU memory planning for KV cache offloading. " * 400).strip()

def ask(question):
    body = json.dumps({
        "model": "qwen25-7b",
        "messages": [
            {"role": "system", "content": doc},
            {"role": "user", "content": question},
        ],
        "max_tokens": 32,
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(
        "http://localhost:8000/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req) as r:
        resp = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    print(f"{dt:.2f}s | {resp['choices'][0]['message']['content'][:80]}")

ask("What is this document about?")
ask("Summarize the main topic in five words.")
PY
```

## 6. Common Pitfalls

- **Host RAM OOM**: Keep `max_local_cpu_size` below 50% of free host RAM (`free -h`), especially when running tensor parallelism where each worker allocates its own CPU cache.
- **No cache hits on slightly modified system prompts**: Dynamic timestamps or request IDs placed at the start of the system prompt bust prefix matching. Put static instructions and documents first, and append dynamic fields at the end.
- **Version mismatch between `vllm` and `lmcache`**: Install matching `vllm` and `lmcache` releases in a clean virtual environment so the KV connector interface matches.

## 7. Clean Up

When your benchmark or batch job finishes, destroy the rented GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
