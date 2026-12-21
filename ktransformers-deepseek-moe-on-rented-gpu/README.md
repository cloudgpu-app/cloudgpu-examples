# KTransformers DeepSeek MoE Hybrid CPU+GPU Serving on a Rented GPU

Run large DeepSeek Mixture-of-Experts (MoE) weights on a rented single-GPU instance by placing shared layers and KV cache in GPU VRAM while offloading cold experts to host RAM with [KTransformers](https://github.com/kvcache-ai/ktransformers).

> Maintained by the CloudGPU team. Estimate VRAM and host RAM budgets before renting with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).

## Prerequisites

- A rented Linux GPU instance with CUDA 12.x, 24 GB–80 GB VRAM (e.g. RTX 4090, L40S, A100, H100), and sufficient host system RAM for quantized MoE weights (e.g. 256 GB–512 GB RAM for 671B Q4_K_M GGUF).
- Python 3.11+ and `cmake` / `ninja` / `g++` for building KTransformers kernels.

## 1. Install KTransformers

```bash
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install packaging ninja cpufeature numpy
git clone https://github.com/kvcache-ai/ktransformers.git
cd ktransformers
git submodule init && git submodule update
USE_BALANCE_SERVE=1 bash install.sh
```

## 2. Launch the OpenAI-Compatible Server

Point `--model_path` to the Hugging Face config directory and `--gguf_path` to the local GGUF weights directory:

```bash
python -m ktransformers.server.main \
  --model_path deepseek-ai/DeepSeek-R1 \
  --gguf_path /workspace/models/DeepSeek-R1-GGUF \
  --optimize_config_path ktransformers/optimize/optimize_rules/DeepSeek-V3-Chat.yaml \
  --cpu_infer 32 \
  --max_new_tokens 2048 \
  --cache_lens 32768 \
  --port 10002
```

Key flags:
- `--cpu_infer`: match physical CPU cores (not hyperthreads) for optimal AMX/AVX-512 expert throughput.
- `--cache_lens`: size the GPU KV cache budget according to available VRAM after shared attention layers are loaded.

## 3. Query via OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:10002/v1", api_key="not-needed")

resp = client.chat.completions.create(
    model="DeepSeek-R1",
    messages=[{"role": "user", "content": "Explain how MLA reduces KV cache memory."}],
    max_tokens=512,
)
print(resp.choices[0].message.content)
```

## Operational Notes

- Pin model downloads to persistent workspace storage so you do not re-download multi-hundred-GB GGUF shards across sessions.
- Monitor both `nvidia-smi` (VRAM headroom for KV cache) and `htop` / `numactl --hardware` (NUMA memory bandwidth) when tuning `--cpu_infer`.
