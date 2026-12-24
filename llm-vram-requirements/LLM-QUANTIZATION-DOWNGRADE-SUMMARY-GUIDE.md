# Quantization GPU Tier Downgrade Summary: How Many Models Drop Into 24 GB / 48 GB / 80 GB? (100 Models, 2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [VRAM Component Breakdown](./LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.md) | [Single-GPU Tier Coverage](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). How much GPU VRAM does quantizing an open-weight LLM from **FP16 → FP8**, **FP8 → INT4**, or **FP16 → INT4** actually save, and how many models newly drop into a single **24 GB, 48 GB, or 80 GB GPU**? From our **100-model open-weight dataset** (`open_llm_vram_dataset.csv`), we generated a 9-row derived quantization downgrade table ([`open_llm_vram_quantization_downgrade_summary.csv`](./open_llm_vram_quantization_downgrade_summary.csv) / [`.jsonl`](./open_llm_vram_quantization_downgrade_summary.jsonl)) across **8K, 32K, and 128K** contexts (`concurrency=1`, FP16 KV cache, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. Quantization VRAM Savings & Single-GPU Tier Unlocks (100 Models, Concurrency = 1)

| Context | Precision Transition | Median VRAM Saved (GB) | Median Total VRAM Cut (%) | Newly Fits 24 GB ([4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[3090](https://cloudgpu.app/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | Newly Fits 48 GB ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[4090 48GB](https://cloudgpu.app/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | Newly Fits 80 GB ([A100](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
|---|---|---:|---:|---:|---:|---:|
| **8K** | **FP16 → FP8** | 16.49 | 46.8% | +16 | +22 | +8 |
| **8K** | **FP8 → INT4** | 8.24 | 44.1% | +22 | +9 | +7 |
| **8K** | **FP16 → INT4** | **24.73** | **70.3%** | **+38** | **+31** | **+15** |
| **32K** | **FP16 → FP8** | 16.49 | 43.4% | +14 | +23 | +4 |
| **32K** | **FP8 → INT4** | 8.24 | 38.2% | +12 | +2 | +12 |
| **32K** | **FP16 → INT4** | **24.73** | **65.0%** | **+26** | **+25** | **+16** |
| **128K** | **FP16 → FP8** | 16.49 | 33.7% | +10 | +16 | +15 |
| **128K** | **FP8 → INT4** | 8.24 | 25.4% | +9 | +5 | +10 |
| **128K** | **FP16 → INT4** | **24.73** | **50.6%** | **+19** | **+21** | **+25** |

---

## 2. Direct Answers to Quantization Downgrade Questions

### How many models move onto a single 24 GB or 48 GB GPU via FP16 → INT4 quantization?
**Direct answer:** At **8K context** (`concurrency=1`), quantizing from **FP16 to INT4** saves a median of **24.73 GB (`-70.3%`)**, newly fitting **+38 models** onto a single **24 GB GPU** ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) and **+31 models** onto a single **48 GB GPU** ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)). Even at **32K context**, FP16 → INT4 unlocks **+26 models** for 24 GB and **+25 models** for 48 GB.

### Why does the percentage VRAM cut from FP16 → INT4 shrink from 70.3% at 8K to 50.6% at 128K?
**Direct answer:** Weight quantization saves the same median **24.73 GB** at every context length (including the 5% weight-proportional overhead), but **FP16 KV cache** does not shrink when you quantize weights. At 128K context, KV cache occupies a much larger share of total VRAM, reducing the total-VRAM percentage cut from **70.3%** (8K) to **65.0%** (32K) and **50.6%** (128K)—though it still newly fits **+25 models** onto a single **80 GB GPU** ([A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)).

---

## 3. Related CloudGPU Resources

- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU Rental for LLM Inference & vLLM:** [LLM Inference](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [vLLM Hosting](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
