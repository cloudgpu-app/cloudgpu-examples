# Run llama.cpp (`llama-server`) on a Rented CloudGPU Instance

Serve GGUF open-weight LLMs with an OpenAI-compatible HTTP API using [`llama-server`](https://github.com/ggml-org/llama.cpp/tree/master/tools/server) on a rented GPU from [CloudGPU](https://cloudgpu.app/rent-gpu?utm_source=github&utm_medium=github&utm_campaign=v4).

## 1. Size VRAM Before Renting

Check weight memory, KV cache, and quantization headroom before choosing a GPU tier using the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) (100 open-weight models, no signup) or the local [`vram-preflight-cli`](../vram-preflight-cli/).

## 2. Launch a GPU Instance

1. Pick an available GPU tier and container image on the [CloudGPU Deploy page](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Review live rates and billing rules on [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, stops when destroyed).
3. Connect to your instance via SSH once it is running.

## 3. Build or Run `llama-server` with CUDA

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j --target llama-server
```

Launch `llama-server` directly from a Hugging Face GGUF repo (example using Qwen2.5-7B-Instruct Q4_K_M):

```bash
./build/bin/llama-server \
  -hf Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M \
  --host 0.0.0.0 \
  --port 8080 \
  --n-gpu-layers 99 \
  --ctx-size 8192 \
  --parallel 4
```

### Common Tuning Flags

- **Quantized KV cache**: add `-ctk q8_0 -ctv q8_0` with `--flash-attn` to reduce KV cache VRAM at longer contexts.
- **Multi-GPU split**: `llama-server` splits layers across visible GPUs automatically (`--split-mode layer`); use `--tensor-split` to weight uneven GPUs.

## 4. Call the OpenAI-Compatible API

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://<YOUR_INSTANCE_HOST>:8080/v1",
    api_key="EMPTY",
)

resp = client.chat.completions.create(
    model="qwen2.5-7b-instruct",
    messages=[{"role": "user", "content": "Explain GGUF quantization in two sentences."}],
)
print(resp.choices[0].message.content)
```

Or check health with `curl`:

```bash
curl http://<YOUR_INSTANCE_HOST>:8080/health
```

## 5. Clean Up When Done

Destroy the instance from the CloudGPU console or API when your session finishes — billing stops when the instance is destroyed. See [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) for current billing details.
