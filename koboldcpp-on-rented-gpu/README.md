# Run KoboldCpp on a Rented CloudGPU Instance

Serve GGUF open-weight LLMs with an OpenAI-compatible HTTP API using [KoboldCpp](https://github.com/LostRuins/koboldcpp) on a rented GPU from [CloudGPU](https://cloudgpu.app/rent-gpu?utm_source=github&utm_medium=github&utm_campaign=v4).

## 1. Size VRAM Before Renting

Check weight memory, GGUF quantization size, and KV cache headroom before choosing a GPU tier using the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) (100 open-weight models, no signup) or the local [`vram-preflight-cli`](../vram-preflight-cli/).

## 2. Launch a GPU Instance

1. Pick an available GPU tier and container image on the [CloudGPU Deploy page](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Review live rates and billing rules on [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, stops when destroyed).
3. Connect to your instance via SSH once it is running.

## 3. Download and Start KoboldCpp with CUDA

```bash
curl -fLo koboldcpp https://github.com/LostRuins/koboldcpp/releases/latest/download/koboldcpp-linux-x64-cuda1210
chmod +x koboldcpp
```

Launch with full GPU offload and FlashAttention (replace `model.gguf` with your downloaded GGUF file):

```bash
./koboldcpp \
  --model ./model.gguf \
  --usecublas \
  --gpulayers 99 \
  --contextsize 8192 \
  --flashattention \
  --host 0.0.0.0 \
  --port 5001
```

### Common Sizing Flags

- **Quantized KV cache**: add `--quantkv 1` (Q8) or `--quantkv 2` (Q4) with `--flashattention` to reduce KV cache VRAM at longer contexts.
- **Multi-GPU**: pass `--tensor_split` (e.g. `--tensor_split 1 1`) to balance layers across multiple rented GPUs.

## 4. Call the OpenAI-Compatible Endpoint

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://<YOUR_INSTANCE_HOST>:5001/v1",
    api_key="EMPTY",
)

resp = client.chat.completions.create(
    model="koboldcpp",
    messages=[{"role": "user", "content": "Explain FlashAttention in two sentences."}],
)
print(resp.choices[0].message.content)
```

Or verify with `curl`:

```bash
curl http://<YOUR_INSTANCE_HOST>:5001/v1/models
```

## 5. Clean Up When Done

Destroy the instance from the CloudGPU console or API when your session finishes — billing stops when the instance is destroyed. See [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) for current billing details.
