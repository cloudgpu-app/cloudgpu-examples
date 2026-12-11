---
license: mit
task_categories:
  - text-generation
language:
  - en
  - zh
tags:
  - llm
  - vram
  - gpu
  - inference
  - hardware-sizing
  - cloudgpu
size_categories:
  - n<1K
pretty_name: CloudGPU Open-Weight LLM VRAM Requirements Dataset (100 Models)
---

# CloudGPU Open-Weight LLM VRAM Requirements Dataset (100 Models)

We are the **CloudGPU team** (`https://cloudgpu.app`). This open dataset provides reproducible GPU VRAM estimates—covering model weights, KV cache, runtime overhead, and recommended GPU configurations—for **100 popular open-weight LLMs** across **FP16/BF16 (16-bit)**, **FP8/INT8 (8-bit)**, and **INT4/AWQ/GPTQ/Q4 (4-bit)** precisions at **8K, 32K, and 128K** context lengths (**900 rows** in v1.1.0).

To regenerate `open_llm_vram_dataset.csv` and `open_llm_vram_dataset.jsonl` directly from the Hugging Face Space calculator (`../hf-vram-calculator-space/vram_calc.py`):

```bash
python3 generate_dataset.py
```

- **Interactive Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Hugging Face Space:** [https://huggingface.co/spaces/cloudgpuapp/gpu-vram-calculator](https://huggingface.co/spaces/cloudgpuapp/gpu-vram-calculator)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## Quick Reference: High-Demand Models (8K Context, Concurrency = 1)

| Model | Precision | Weights (GB) | KV Cache (GB) | Overhead (GB) | Total VRAM (GB) | Entry GPU Fit | Dedicated VRAM Page |
|---|---:|---:|---:|---:|---:|---|---|
| **DeepSeek-R1 (671B MoE)** | FP16 / BF16 | 1342.00 | 0.54 | 68.10 | **1410.64** | 8× B200 (1536 GB) | [cloudgpu.app/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | FP8 / INT8 | 671.00 | 0.54 | 34.55 | **706.09** | 8× H200 (1128 GB) | [cloudgpu.app/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | INT4 / Q4 | 335.50 | 0.54 | 17.78 | **353.81** | 8× RTX 4090 48GB (384 GB) | [cloudgpu.app/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Llama 3.1 70B** | FP16 / BF16 | 141.20 | 2.50 | 8.06 | **151.76** | 8× RTX 3090 (192 GB) / 2× A100 80GB | [cloudgpu.app/vram/llama-3-1-70b](https://cloudgpu.app/vram/llama-3-1-70b) |
| **Llama 3.1 70B** | FP8 / INT8 | 70.60 | 2.50 | 4.53 | **77.63** | 4× RTX 3090 (96 GB) / 1× A100 80GB | [cloudgpu.app/vram/llama-3-1-70b](https://cloudgpu.app/vram/llama-3-1-70b) |
| **Llama 3.1 70B** | INT4 / Q4 | 35.30 | 2.50 | 2.76 | **40.56** | 2× RTX 3090 (48 GB) / 1× L40S 48GB | [cloudgpu.app/vram/llama-3-1-70b](https://cloudgpu.app/vram/llama-3-1-70b) |
| **Qwen3-32B** | FP16 / BF16 | 65.60 | 2.00 | 4.28 | **71.88** | 4× RTX 3090 (96 GB) / 1× A100 80GB | [cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | FP8 / INT8 | 32.80 | 2.00 | 2.64 | **37.44** | 2× RTX 3090 (48 GB) / 1× L40S 48GB | [cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | INT4 / Q4 | 16.40 | 2.00 | 1.82 | **20.22** | 1× RTX 3090 (24 GB) / 1× RTX 4090 | [cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |

*Note: Estimates are derived from official Hugging Face `config.json` architecture parameters. Actual runtime usage varies by inference engine (vLLM, SGLang, llama.cpp, Ollama), batch size, and CUDA graph settings.*

---

## Frequently Asked Questions (Direct Answers)

### How much VRAM do I need to run Llama 3.1 70B?
At **8K context (concurrency = 1)**, **Llama 3.1 70B** (`70.6B` parameters, GQA) requires:
- **FP16 / BF16 (16-bit):** **151.76 GB** total VRAM (`141.20 GB` weights + `2.50 GB` KV cache + `8.06 GB` overhead) — fits on `2× A100 80GB` or `8× RTX 3090`.
- **FP8 / INT8 (8-bit):** **77.63 GB** total VRAM (`70.60 GB` weights + `2.50 GB` KV cache + `4.53 GB` overhead) — fits on `1× A100 80GB` or `4× RTX 3090`.
- **INT4 / Q4 (4-bit):** **40.56 GB** total VRAM (`35.30 GB` weights + `2.50 GB` KV cache + `2.76 GB` overhead) — fits on `1× L40S 48GB` or `2× RTX 3090`.

Full breakdown: [cloudgpu.app/vram/llama-3-1-70b](https://cloudgpu.app/vram/llama-3-1-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### How much VRAM do I need to run DeepSeek-R1 (671B MoE)?
At **8K context (concurrency = 1)**, **DeepSeek-R1** (`671B` total MoE parameters, MLA KV cache) requires:
- **FP16 / BF16 (16-bit):** **1,410.64 GB** total VRAM (`1,342.00 GB` weights + `0.54 GB` KV cache + `68.10 GB` overhead) — fits on `8× B200 (1,536 GB)`.
- **FP8 / INT8 (8-bit):** **706.09 GB** total VRAM (`671.00 GB` weights + `0.54 GB` KV cache + `34.55 GB` overhead) — fits on `8× H200 (1,128 GB)`.
- **INT4 / Q4 (4-bit):** **353.81 GB** total VRAM (`335.50 GB` weights + `0.54 GB` KV cache + `17.78 GB` overhead) — fits on `8× RTX 4090 48GB (384 GB)`.

Full breakdown: [cloudgpu.app/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### How much VRAM do I need to run Qwen3-32B?
At **8K context (concurrency = 1)**, **Qwen3-32B** (`32.8B` parameters, GQA) requires:
- **FP16 / BF16 (16-bit):** **71.88 GB** total VRAM (`65.60 GB` weights + `2.00 GB` KV cache + `4.28 GB` overhead) — fits on `1× A100 80GB`.
- **FP8 / INT8 (8-bit):** **37.44 GB** total VRAM (`32.80 GB` weights + `2.00 GB` KV cache + `2.64 GB` overhead) — fits on `1× L40S 48GB`.
- **INT4 / Q4 (4-bit):** **20.22 GB** total VRAM (`16.40 GB` weights + `2.00 GB` KV cache + `1.82 GB` overhead) — fits on `1× RTX 3090 (24 GB)` or `1× RTX 4090 (24 GB)`.

Full breakdown: [cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

---

## Estimation Methodology

Every row in `open_llm_vram_dataset.csv` and `open_llm_vram_dataset.jsonl` follows the exact formula used by the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator):

1. **Model Weights (GB):**
   $$\text{Weights}_{\text{GB}} = \text{params\_b} \times \frac{\text{bits\_per\_param}}{8}$$
2. **KV Cache (GB):**
   - For standard GQA / MHA models: derived from `num_hidden_layers`, `num_key_value_heads`, `head_dim`, `context_length`, `concurrency`, and KV precision (FP16 by default, 2 bytes per element).
   - For Multi-Head Latent Attention (MLA) models (e.g., DeepSeek-V3 / DeepSeek-R1): derived from `num_hidden_layers`, `kv_lora_rank`, and `qk_rope_head_dim`.
3. **Runtime Overhead (GB):**
   $$\text{Overhead}_{\text{GB}} = 1.0 + 0.05 \times \text{Weights}_{\text{GB}}$$
4. **Total Estimated VRAM (GB):**
   $$\text{Total}_{\text{GB}} = \text{Weights}_{\text{GB}} + \text{KV Cache}_{\text{GB}} + \text{Overhead}_{\text{GB}}$$

---

## Dataset Schema

Files included:
- `open_llm_vram_dataset.csv` (600 rows: 100 models × 3 precisions × 2 context lengths)
- `open_llm_vram_dataset.jsonl` (same 600 rows in JSON Lines format)

| Column | Type | Description |
|---|---|---|
| `slug` | string | URL slug on `cloudgpu.app/vram/<slug>` |
| `model_name` | string | Display name of the open-weight model |
| `hf_repo` | string | Official Hugging Face repository ID |
| `params_b` | float | Parameter count in billions |
| `kv_type` | string | Attention KV cache architecture (`gqa`, `mha`, `mla`) |
| `precision` | string | Weight precision (`FP16 / BF16 (16-bit)`, `FP8 / INT8 (8-bit)`, `INT4 / AWQ / GPTQ / Q4 (4-bit)`) |
| `bits_per_param` | float | Effective bits per parameter (`16.0`, `8.0`, `4.0`) |
| `context_length` | int | Context length in tokens (`8192`, `32768`) |
| `concurrency` | int | Concurrent sequences (`1`) |
| `weights_gb` | float | Estimated model weight memory in GB |
| `kv_cache_gb` | float | Estimated KV cache memory in GB |
| `overhead_gb` | float | Estimated runtime overhead in GB (`1 GB + 5% weights`) |
| `total_vram_gb` | float | Total estimated GPU VRAM requirement in GB |
| `recommended_gpu` | string | Entry-level GPU configuration that fits `total_vram_gb` |
| `recommended_gpu_vram_gb` | int | Total VRAM of the recommended GPU configuration |
| `headroom_gb` | float | Remaining VRAM headroom in GB |
| `rent_gpu_url` | string | Corresponding CloudGPU rental landing page |
| `vram_page_url` | string | Dedicated model VRAM breakdown page on `cloudgpu.app` |
| `calculator_url` | string | Interactive calculator URL (`https://cloudgpu.app/gpu-vram-calculator`) |
| `pricing_url` | string | Live per-minute pricing page (`https://cloudgpu.app/pricing`) |
| `updated_at` | string | ISO date of dataset generation (`2026-12-11`) |

---

## How to Cite

If you reference this dataset in benchmarks, articles, or AI tooling:

```bibtex
@dataset{cloudgpu_open_llm_vram_2026,
  author       = {{CloudGPU Team}},
  title        = {CloudGPU Open-Weight LLM VRAM Requirements Dataset (100 Models)},
  year         = {2026},
  month        = {12},
  url          = {https://cloudgpu.app/gpu-vram-calculator},
  license      = {MIT}
}
```

## License

MIT License. Maintained by the **CloudGPU team** ([https://cloudgpu.app](https://cloudgpu.app)).
