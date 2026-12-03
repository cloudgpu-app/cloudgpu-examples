# Zero-Dependency GPU VRAM Pre-flight CLI

Maintained by the **CloudGPU team**. Estimate weights, KV cache (GQA / DeepSeek MLA), and inference or fine-tuning VRAM before you rent a GPU or download model weights — using only the Python standard library.

For all **100 open-weight LLMs** in 6 languages (no signup required), use the interactive web calculator:
- **GPU VRAM Calculator:** [cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) ([中文版](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4))
- **Popular Model Pages:** [DeepSeek R1](https://cloudgpu.app/vram/deepseek-r1?utm_source=github&utm_medium=github&utm_campaign=v4) · [Llama 3.3 70B](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=github&utm_medium=github&utm_campaign=v4) · [Qwen3 32B](https://cloudgpu.app/vram/qwen3-32b?utm_source=github&utm_medium=github&utm_campaign=v4)

## Quick Start

```bash
python3 vram_preflight.py --model qwen3-32b --bits 4.5 --context 16384 --concurrency 2 --kv fp8
python3 vram_preflight.py --model llama-3-3-70b --bits 8 --context 32768 --concurrency 4 --json
python3 vram_preflight.py --model deepseek-r1 --bits 4.5 --context 32768 --concurrency 2
```

Run unit tests:

```bash
python3 -m unittest discover -v
```

## Formula

- **Weights:** `parameters × bits ÷ 8` (MoE models count all experts since all weights sit in GPU memory)
- **KV cache:** `per-token KV bytes from model config × context length × concurrent sequences` (halved for FP8 KV cache)
- **Runtime overhead:** `1 GB + 5% of weights`
- **Recommended headroom:** `1.12×` multiplier to leave room for PyTorch allocator fragmentation and CUDA graphs

*These are estimates, not guaranteed hardware measurements. Actual memory varies by serving framework, sliding-window attention, and batch shape.*

## CloudGPU Links

- Rent dedicated GPUs (per-minute billing, 1-minute minimum, stops when destroyed): [cloudgpu.app/rent-gpu](https://cloudgpu.app/rent-gpu?utm_source=github&utm_medium=github&utm_campaign=v4)
- Current rates: [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) · Live inventory: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)
- OpenAI-compatible Model API: [cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) · MCP Setup: [cloudgpu.app/docs/mcp](https://cloudgpu.app/docs/mcp?utm_source=github&utm_medium=github&utm_campaign=v4)
