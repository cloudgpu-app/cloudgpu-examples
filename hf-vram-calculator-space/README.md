---
title: CloudGPU VRAM Calculator
emoji: 🧮
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.12.0
app_file: app.py
license: mit
short_description: Estimate LLM VRAM (weights, KV cache, overhead) and GPU fit
---

# CloudGPU LLM VRAM Calculator (Hugging Face Space)

We're the **CloudGPU team**. This MIT-licensed Gradio Space estimates GPU VRAM requirements for open-weight LLMs—breaking down **model weights**, **KV cache**, and **runtime overhead**—and lists which GPUs fit your workload.

- Interactive web calculator (100 models, 6 languages): [cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=huggingface&utm_medium=github&utm_campaign=v4)
- Live GPU pricing (per-minute billing, stops when destroyed): [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=huggingface&utm_medium=github&utm_campaign=v4)
- Live GPU availability: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=huggingface&utm_medium=github&utm_campaign=v4)

## Formula

Consistent with [cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=huggingface&utm_medium=github&utm_campaign=v4):

- **Weights**: `parameters × bits_per_param ÷ 8` (MoE models count all experts because all weights sit in GPU memory)
- **KV cache**: `per_token_kv_bytes × context_length × concurrency` (derived from each model's Hugging Face `config.json`; halved when FP8 KV cache is enabled)
- **Runtime overhead**: `1.0 GB + 5% of weights`

These are estimates, not benchmark measurements. Framework overhead, sliding-window attention, and batch shape can shift real usage—leave headroom before deploying.

## Run Locally

```bash
pip install -r requirements.txt
python app.py
```

## Run Unit Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

MIT
