# Run Hugging Face TGI on a Rented CloudGPU Instance

Serve open-weight LLMs with an OpenAI-compatible HTTP API using [Text Generation Inference (TGI)](https://huggingface.co/docs/text-generation-inference) on a rented GPU from [CloudGPU](https://cloudgpu.app/rent-gpu?utm_source=github&utm_medium=github&utm_campaign=v4).

## 1. Size VRAM Before Renting

Check weight memory, KV cache, and concurrency headroom before picking a GPU tier using the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) (100 open-weight models, no signup) or the local [`vram-preflight-cli`](../vram-preflight-cli/).

## 2. Launch a GPU Instance

1. Pick an available GPU tier and container image on the [CloudGPU Deploy page](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Review live rates and billing rules on [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, stops when destroyed).
3. Connect to your instance via SSH once it is running.

## 3. Start TGI with Docker

```bash
export MODEL_ID="Qwen/Qwen2.5-7B-Instruct"
export HF_TOKEN="YOUR_HF_TOKEN" # only needed for gated models

docker run --gpus all --shm-size 1g -p 8080:80 \
  -e HUGGING_FACE_HUB_TOKEN="$HF_TOKEN" \
  -v "$PWD/data:/data" \
  ghcr.io/huggingface/text-generation-inference:latest \
  --model-id "$MODEL_ID" \
  --max-input-tokens 4096 \
  --max-total-tokens 8192
```

### Common Sizing Flags

- **Multi-GPU tensor parallelism**: add `--num-shard 2` (or `4` / `8` to match your rented GPU count).
- **Quantization**: pass `--quantize bitsandbytes-nf4` or `--quantize fp8` (on supported GPUs) to reduce weight memory.

## 4. Call the OpenAI-Compatible Messages API

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://<YOUR_INSTANCE_HOST>:8080/v1",
    api_key="EMPTY",
)

resp = client.chat.completions.create(
    model="tgi",
    messages=[{"role": "user", "content": "Explain continuous batching in two sentences."}],
)
print(resp.choices[0].message.content)
```

Or check health with `curl`:

```bash
curl http://<YOUR_INSTANCE_HOST>:8080/health
```

## 5. Clean Up When Done

Destroy the instance from the CloudGPU console or API when your session finishes — billing stops when the instance is destroyed. See [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) for current billing details.
