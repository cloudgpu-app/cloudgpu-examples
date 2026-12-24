# FP8 KV Cache GPU Tier Downgrade Summary: How Many Models Drop Into 24 GB / 48 GB / 80 GB / 141 GB at Concurrency = 4? (100 Models, 2026)

[← Back to Dataset README](./README.md) | [Interactive GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Quantization GPU Downgrade](./LLM-QUANTIZATION-DOWNGRADE-SUMMARY-GUIDE.md) | [Concurrency=4 Tier Coverage](./LLM-C4-GPU-TIER-COVERAGE-SUMMARY-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). At **concurrency = 4**, how much GPU VRAM does switching KV cache from **FP16 to FP8** actually save, and how many open-weight LLMs newly drop into a single **24 GB, 48 GB, 80 GB, or 141 GB GPU**? From our **1,200-row concurrency=4 dataset** (`open_llm_vram_concurrency_fp8kv.csv`, 100 models), we generated a 6-row derived summary table ([`open_llm_vram_fp8kv_downgrade_summary.csv`](./open_llm_vram_fp8kv_downgrade_summary.csv) / [`.jsonl`](./open_llm_vram_fp8kv_downgrade_summary.jsonl)) across **32K and 128K** contexts and **FP16, FP8, and INT4** weight precisions (`Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. FP16 KV → FP8 KV Savings & Single-GPU Tier Unlocks (100 Models, Concurrency = 4)

| Context | Weight Precision | Median VRAM Saved (GB) | Median Total VRAM Cut (%) | Newly Fits 24 GB ([4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[3090](https://cloudgpu.app/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | Newly Fits 48 GB ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[4090 48GB](https://cloudgpu.app/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | Newly Fits 80 GB ([A100](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | Newly Fits 141 GB ([H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
|---|---|---:|---:|---:|---:|---:|---:|
| **32K** | **FP16** | 10.00 | 15.7% | +8 | +9 | +2 | +0 |
| **32K** | **FP8** | 10.00 | 23.7% | +12 | +5 | +2 | +0 |
| **32K** | **INT4** | **10.00** | **31.7%** | **+20** | **+15** | **+3** | **+1** |
| **128K** | **FP16** | 40.00 | 32.3% | +1 | +11 | +15 | +17 |
| **128K** | **FP8** | 40.00 | 39.2% | +10 | +17 | +21 | +15 |
| **128K** | **INT4** | **40.00** | **43.7%** | **+11** | **+24** | **+23** | **+25** |

---

## 2. Direct Answers to FP8 KV Cache Downgrade Questions

### How many models move onto a single 48 GB, 80 GB, or 141 GB GPU with FP8 KV cache at 128K (concurrency = 4)?
**Direct answer:** At **128K context (`concurrency=4`)**, enabling **FP8 KV cache** saves a median of **40.00 GB** across all weight precisions (`-32.3%` at FP16, `-39.2%` at FP8, `-43.7%` at INT4). With **INT4 weights**, switching from FP16 KV to FP8 KV newly fits **+24 models** onto a single **48 GB GPU** ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)), **+23 models** onto a single **80 GB GPU** ([A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)), and **+25 models** onto a single **141 GB GPU** ([H200](https://cloudgpu.app/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)).

### Why does FP8 KV cache cut a larger percentage of total VRAM when weights are INT4?
**Direct answer:** Switching KV cache from FP16 to FP8 halves the KV cache footprint regardless of weight precision (saving a median **10.00 GB** at 32K and **40.00 GB** at 128K for `concurrency=4`). Because **INT4 weights** shrink the weight portion of total VRAM, KV cache makes up a much larger share of the remaining memory—so FP8 KV cache cuts **31.7%** of total VRAM at 32K (unlocking **+20 models** on a single 24 GB GPU) and **43.7%** at 128K.

---

## 3. Related CloudGPU Resources

- **Interactive GPU VRAM Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU Rental for LLM Inference & vLLM:** [LLM Inference](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [vLLM Hosting](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Maintained by the **CloudGPU team** (`https://cloudgpu.app`).*
