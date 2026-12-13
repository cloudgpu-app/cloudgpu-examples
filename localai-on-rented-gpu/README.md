# Run LocalAI on a Rented CloudGPU Instance

Serve open-weight LLMs, embeddings, speech, and image models behind an OpenAI-compatible HTTP API using [LocalAI](https://github.com/mudler/LocalAI) with CUDA acceleration on a rented GPU from [CloudGPU](https://cloudgpu.app/rent-gpu?utm_source=github&utm_medium=github&utm_campaign=v4).

## 1. Size VRAM Before Renting

Check weight memory, KV cache, and quantization headroom before picking a GPU tier using the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) (100 open-weight models, no signup) or the local [`vram-preflight-cli`](../vram-preflight-cli/).

## 2. Launch a GPU Instance

1. Pick an available GPU tier and container image on the [CloudGPU Deploy page](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Review live rates and billing rules on [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, stops when destroyed).
3. Connect to your instance via SSH once it is running.

## 3. Start LocalAI with CUDA (Docker)

```bash
docker run -ti --name local-ai --gpus all -p 8080:8080 \
  -v "$PWD/models:/models" \
  localai/localai:latest-gpu-nvidia-cuda-12
```

Install a model from the LocalAI gallery (or run one directly via `local-ai run <model>`):

```bash
docker exec -it local-ai local-ai models install qwen2.5-7b-instruct
```

## 4. Call the OpenAI-Compatible Endpoint

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://<YOUR_INSTANCE_HOST>:8080/v1",
    api_key="EMPTY",
)

resp = client.chat.completions.create(
    model="qwen2.5-7b-instruct",
    messages=[{"role": "user", "content": "Explain KV cache in two sentences."}],
)
print(resp.choices[0].message.content)
```

Or verify with `curl`:

```bash
curl http://<YOUR_INSTANCE_HOST>:8080/v1/models
```

## 5. Clean Up When Done

Destroy the instance from the CloudGPU console or API when your session finishes — billing stops when the instance is destroyed. See [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) for current billing details.
