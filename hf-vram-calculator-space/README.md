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

## Quick VRAM Answers / 常见显存速查 (8K Context, Concurrency = 1)

All numbers below come directly from `vram_calc.py` and the [CloudGPU Open-Weight LLM VRAM Requirements Dataset](../llm-vram-requirements/README.md) (v1.1.0, 100 models × 3 precisions × 3 context lengths):

- **How much VRAM does Llama 3.3 70B need?** (`70.6B` params, GQA)
  - **FP16/BF16:** **151.76 GB** (`141.20 GB` weights + `2.50 GB` KV + `8.06 GB` overhead) → `2× A100 80GB` or `8× RTX 3090`
  - **FP8/INT8:** **77.63 GB** (`70.60 GB` weights + `2.50 GB` KV + `4.53 GB` overhead) → `1× A100 80GB` or `4× RTX 3090`
  - **INT4/Q4:** **40.56 GB** (`35.30 GB` weights + `2.50 GB` KV + `2.76 GB` overhead) → `1× L40S 48GB` or `2× RTX 3090`
  - Model page: [cloudgpu.app/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=huggingface&utm_medium=github&utm_campaign=v4)
- **How much VRAM does DeepSeek-R1 (671B MoE) need?** (`671B` total params, MLA KV cache)
  - **FP16/BF16:** **1410.64 GB** (`1342.00 GB` weights + `0.54 GB` KV + `68.10 GB` overhead) → `8× B200`
  - **FP8/INT8:** **706.09 GB** (`671.00 GB` weights + `0.54 GB` KV + `34.55 GB` overhead) → `8× H200`
  - **INT4/Q4:** **353.81 GB** (`335.50 GB` weights + `0.54 GB` KV + `17.78 GB` overhead) → `8× RTX 4090 48GB`
  - Model page: [cloudgpu.app/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=huggingface&utm_medium=github&utm_campaign=v4)
- **How much VRAM does Qwen3-32B need?** (`32.8B` params, GQA)
  - **FP16/BF16:** **71.88 GB** (`65.60 GB` weights + `2.00 GB` KV + `4.28 GB` overhead) → `1× A100 80GB` or `4× RTX 3090`
  - **FP8/INT8:** **37.44 GB** (`32.80 GB` weights + `2.00 GB` KV + `2.64 GB` overhead) → `1× L40S 48GB` or `2× RTX 3090`
  - **INT4/Q4:** **20.22 GB** (`16.40 GB` weights + `2.00 GB` KV + `1.82 GB` overhead) → `1× RTX 3090 / RTX 4090 (24 GB)`
  - Model page: [cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=huggingface&utm_medium=github&utm_campaign=v4)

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

## Worked example: Qwen3-32B at 32K context

Run these offline estimates from this directory. Each row holds weights at 4 bits and gives every concurrent sequence a full 32,768-token budget.

```sh
python vram_calc.py --model qwen3-32b --bits 4 --context 32768 --concurrency 1 --json
python vram_calc.py --model qwen3-32b --bits 4 --context 32768 --concurrency 2 --json
python vram_calc.py --model qwen3-32b --bits 4 --context 32768 --concurrency 2 --fp8-kv --json
```

| Concurrent sequences | KV precision | Estimated KV cache (GiB) | CLI total estimate |
| --- | --- | ---: | ---: |
| 1 | 16-bit | 8.00 | 26.22 |
| 2 | 16-bit | 16.00 | 34.22 |
| 2 | FP8 | 8.00 | 26.22 |

The CLI's displayed total combines a decimal weight estimate with a binary KV-cache estimate under its `total_gb` field. Treat it as a planning approximation. FP8 changes KV storage while weights stay at 4 bits. Before using the FP8 row, check support in your serving backend and measure peak memory with concurrent requests of representative lengths. See the [Qwen3-32B model sizing page](https://cloudgpu.app/vram/qwen3-32b?utm_source=github&utm_medium=github&utm_campaign=v4), the [interactive calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) and the [Hugging Face Space](https://huggingface.co/spaces/cloudgpuapp/gpu-vram-calculator).

## License

MIT
