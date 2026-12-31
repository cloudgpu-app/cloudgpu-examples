# vLLM Multimodal Video Input Serving on a Rented GPU

Serve video-understanding vision-language models (such as Qwen2.5-VL) on a rented GPU with vLLM's `--limit-mm-per-prompt` and `--mm-processor-kwargs` controls to keep frame-token VRAM usage predictable.

> Maintained by the CloudGPU team. Estimate model weights and multimodal KV cache budgets before renting with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).

## Prerequisites

- A rented Linux GPU instance with CUDA 12.x and 24 GB-80 GB VRAM (e.g. RTX 4090, L40S, A100, H100).
- `vllm` with video dependencies installed (`pip install -U "vllm[video]"`).

## 1. Launch vLLM with Video Limits

Cap per-prompt video count and frame sampling rate (`fps`) so long clips do not overflow `--max-model-len`:

```bash
vllm serve Qwen/Qwen2.5-VL-7B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --limit-mm-per-prompt '{"video": 1, "image": 4}' \
  --mm-processor-kwargs '{"fps": 1.0, "max_pixels": 360448}' \
  --gpu-memory-utilization 0.90 \
  --max-model-len 32768
```

## 2. Query with a Video URL via OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")

resp = client.chat.completions.create(
    model="Qwen/Qwen2.5-VL-7B-Instruct",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": "https://example.com/sample.mp4"}},
                {"type": "text", "text": "Summarize the key events with timestamps."},
            ],
        }
    ],
    max_tokens=256,
)
print(resp.choices[0].message.content)
```

## Operational Notes

- Each sampled video frame expands into dozens to hundreds of visual tokens; tune `fps` and `max_pixels` before raising `--max-model-len`.
- For local video files on the instance, pass `--allowed-local-media-path /workspace/media` to `vllm serve` and reference `file:///workspace/media/clip.mp4`.
