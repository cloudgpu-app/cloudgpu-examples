# SGLang Multimodal Vision Serving on a Rented GPU

We're the CloudGPU team. This guide shows how to serve a vision-language model (VLM) with SGLang on a rented GPU instance and send image + text requests through the OpenAI-compatible Chat Completions API.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## 1. Install SGLang

```bash
pip install --upgrade "sglang[all]"
```

## 2. Launch SGLang with a vision-language checkpoint

Replace `<vlm-model-repo>` with a vision-language checkpoint supported by SGLang (for example a Qwen2.5-VL, InternVL, or LLaVA-OneVision checkpoint from Hugging Face). Set `--chat-template` if the model card specifies a dedicated vision template.

```bash
python3 -m sglang.launch_server \
  --model-path <vlm-model-repo> \
  --mem-fraction-static 0.85 \
  --host 0.0.0.0 \
  --port 30000
```

For multi-GPU checkpoints, add `--tp <num-gpus>` (for example `--tp 2` or `--tp 4`).

## 3. Send an image URL request

```bash
curl http://127.0.0.1:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<vlm-model-repo>",
    "messages": [
      {
        "role": "user",
        "content": [
          {"type": "text", "text": "Summarize the key layout and text visible in this image."},
          {
            "type": "image_url",
            "image_url": {"url": "https://example.com/sample-diagram.png"}
          }
        ]
      }
    ],
    "max_tokens": 256
  }'
```

## 4. Send a local image as base64 (Python)

```python
import base64
from pathlib import Path
from openai import OpenAI

image_b64 = base64.b64encode(Path("sample.png").read_bytes()).decode("utf-8")

client = OpenAI(base_url="http://127.0.0.1:30000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="<vlm-model-repo>",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Extract the table rows as JSON."},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                },
            ],
        }
    ],
    max_tokens=512,
)
print(resp.choices[0].message.content)
```

## 5. Practical tuning notes

- **Image resolution vs. KV cache**: High-resolution images expand into many vision tokens. If you hit OOM under concurrency, lower `--mem-fraction-static` slightly or resize oversized inputs before encoding.
- **RadixAttention prefix reuse**: Sending repeated system prompts or shared reference images benefits from SGLang's default RadixAttention prefix cache.

## Cleanup

Destroy the instance when finished so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
