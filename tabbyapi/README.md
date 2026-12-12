# Run TabbyAPI (ExLlamaV2) on a Rented CloudGPU Instance

Serve EXL2-quantized open-weight LLMs with an OpenAI-compatible HTTP API using [TabbyAPI](https://github.com/theroyallab/tabbyAPI) on a rented GPU from [CloudGPU](https://cloudgpu.app/rent-gpu?utm_source=github&utm_medium=github&utm_campaign=v4).

## 1. Size VRAM Before Renting

Check weight memory, quantization bits per weight, and KV cache headroom before choosing a GPU tier using the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) (100 open-weight models, no signup) or the local [`vram-preflight-cli`](../vram-preflight-cli/).

## 2. Launch a GPU Instance

1. Pick an available GPU tier and container image on the [CloudGPU Deploy page](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Review live rates and billing rules on [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, stops when destroyed).
3. Connect to your instance via SSH once it is running.

## 3. Install and Start TabbyAPI

```bash
git clone https://github.com/theroyallab/tabbyAPI.git
cd tabbyAPI
cp config_sample.yml config.yml
./start.sh --gpu-lib cu121
```

Edit `config.yml` to bind to `0.0.0.0:5000`, point `model.model_dir` at your downloaded EXL2 model folder, and optionally set `cache_mode: Q4` or `Q8` to reduce KV cache VRAM at long context lengths.

## 4. Call the OpenAI-Compatible Endpoint

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://<YOUR_INSTANCE_HOST>:5000/v1",
    api_key="<YOUR_TABBY_API_KEY>",
)

resp = client.chat.completions.create(
    model="default",
    messages=[{"role": "user", "content": "Explain EXL2 quantization in two sentences."}],
)
print(resp.choices[0].message.content)
```

Or verify with `curl`:

```bash
curl http://<YOUR_INSTANCE_HOST>:5000/v1/models \
  -H "Authorization: Bearer <YOUR_TABBY_API_KEY>"
```

## 5. Clean Up When Done

Destroy the instance from the CloudGPU console or API when your session finishes — billing stops when the instance is destroyed. See [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) for current billing details.
