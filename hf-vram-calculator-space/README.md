---
title: CloudGPU VRAM Calculator
emoji: 🧮
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.12.0
app_file: app.py
license: mit
short_description: Estimate LLM VRAM (weights, KV cache, overhead) in EN/ZH/JA
---

# CloudGPU LLM VRAM Calculator (Hugging Face Space)

We're the **CloudGPU team** (我们是 **CloudGPU 团队** / **CloudGPU チーム**). This MIT-licensed Gradio Space estimates GPU VRAM requirements for open-weight LLMs in **English, 中文, and 日本語**—breaking down **model weights**, **KV cache**, and **runtime overhead**—and lists which GPU configurations fit your workload.

- Interactive web calculator (100 models, 6 languages):
  - English: [cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=huggingface&utm_medium=github&utm_campaign=v4)
  - 中文: [cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=huggingface&utm_medium=github&utm_campaign=v4)
  - 日本語: [cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=huggingface&utm_medium=github&utm_campaign=v4)
- Live GPU pricing (per-minute billing, 1-minute minimum, stops when destroyed): [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=huggingface&utm_medium=github&utm_campaign=v4)
- Live GPU availability: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=huggingface&utm_medium=github&utm_campaign=v4)

## How to Use / 使用方法 / 使い方

1. **Select Language**: Switch between `English`, `中文`, and `日本語` at the top of the app.
2. **Pick a Model & Precision**: Choose an LLM (e.g., DeepSeek-R1, Llama 3.3 70B, Qwen3-32B) and quantization (`FP16/BF16`, `FP8/INT8`, `INT4/AWQ/GPTQ/Q4`).
3. **Set Context & Concurrency**: Adjust context length (2K–128K tokens), concurrent sequences (1–32), and toggle **FP8 KV Cache** to halve KV memory.
4. **Review GPU Fit**: Check the VRAM breakdown and headroom across single-GPU and multi-GPU configurations.

## Formula / 估算公式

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

### CLI Usage (no Gradio required)

```bash
python vram_calc.py --list-models
python vram_calc.py --model qwen3-32b --bits 4 --context 32768 --concurrency 1
python vram_calc.py --model deepseek-r1 --bits 4 --context 32768 --fp8-kv --json
python vram_calc.py --fit-vram 24 --bits 4 --context 8192
python vram_calc.py --model qwen3-32b --compare-precisions --context 32768
python vram_calc.py --model qwen3-32b --max-context-vram 24 --bits 4 --fp8-kv
python vram_calc.py --model qwen3-32b --max-concurrency-vram 80 --bits 4 --context 8192 --fp8-kv
python vram_calc.py --model qwen3-32b --lora-train --bits 4 --context 2048 --lora-rank 16
```

## License

MIT
