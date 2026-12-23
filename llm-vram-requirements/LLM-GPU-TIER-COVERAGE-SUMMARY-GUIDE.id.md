# Ringkasan Cakupan Tingkat VRAM GPU Tunggal: 24 GB hingga 192 GB (100 Model LLM Open-Weight, 2026)

[← Kembali ke README Dataset (ID)](./README.id.md) | [Kalkulator VRAM GPU Interaktif (ID)](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Pertumbuhan VRAM Konteks (8K→128K)](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.id.md) | [English Version](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Berapa banyak LLM *open-weight* yang muat di satu **GPU 24 GB, 32 GB, 48 GB, 80 GB, 141 GB, atau 192 GB**, dan berapa ukuran parameter terbesar yang dapat dijalankan oleh setiap tingkat GPU? Dari **dataset 100 model open-weight** kami (`open_llm_vram_dataset.csv`), kami menghasilkan tabel ringkasan cakupan turunan 9 baris ([`open_llm_vram_gpu_tier_coverage_summary.csv`](./open_llm_vram_gpu_tier_coverage_summary.csv) / [`.jsonl`](./open_llm_vram_gpu_tier_coverage_summary.jsonl)) pada panjang konteks **8K, 32K, dan 128K** × presisi **FP16, FP8, dan INT4** (`concurrency=1`, FP16 KV cache, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. Cakupan Model GPU Tunggal di 6 Tingkat VRAM (100 Model, Concurrency = 1)

| Konteks | Presisi | 24 GB ([4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[3090](https://cloudgpu.app/id/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 32 GB ([5090](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 48 GB ([L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[4090 48GB](https://cloudgpu.app/id/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 80 GB ([A100](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 141 GB ([H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 192 GB ([B200](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
|---|---|---:|---:|---:|---:|---:|---:|
| **8K** | **FP16** | 38 (maks 10.3B) | 42 (maks 14.0B) | 54 (maks 21.0B) | 75 (maks 34.8B) | 77 (maks 46.7B) | 85 (maks 78.0B) |
| **8K** | **FP8** | 54 (maks 21.0B) | 59 (maks 24.0B) | 76 (maks 41.9B) | 83 (maks 72.7B) | 89 (maks 123.0B) | 90 (maks 141.0B) |
| **8K** | **INT4** | **76** (maks 41.9B) | **77** (maks 46.7B) | **85** (maks 78.0B) | **90** (maks 141.0B) | **91** (maks 235.0B) | **92** (maks 355.0B) |
| **32K** | **FP16** | 35 (maks 9.4B) | 38 (maks 12.2B) | 52 (maks 21.0B) | 73 (maks 33.7B) | 77 (maks 46.7B) | 85 (maks 78.0B) |
| **32K** | **FP8** | 49 (maks 15.9B) | 58 (maks 24.0B) | 75 (maks 34.8B) | 77 (maks 46.7B) | 88 (maks 116.8B) | 90 (maks 141.0B) |
| **32K** | **INT4** | **61** (maks 32.0B) | **76** (maks 46.7B) | **77** (maks 46.7B) | **89** (maks 123.0B) | **91** (maks 235.0B) | **91** (maks 235.0B) |
| **128K** | **FP16** | 17 (maks 8.0B) | 26 (maks 9.4B) | 40 (maks 15.9B) | 60 (maks 32.0B) | 77 (maks 46.7B) | 82 (maks 70.6B) |
| **128K** | **FP8** | 27 (maks 15.7B) | 39 (maks 21.0B) | 56 (maks 32.0B) | 75 (maks 46.7B) | 88 (maks 116.8B) | 90 (maks 141.0B) |
| **128K** | **INT4** | **36** (maks 21.0B) | **45** (maks 32.0B) | **61** (maks 46.7B) | **85** (maks 116.8B) | **90** (maks 141.0B) | **91** (maks 235.0B) |

---

## 2. Jawaban Langsung Pertanyaan Pemilihan GPU Tunggal

### Berapa banyak LLM open-weight yang muat di GPU 24 GB vs 32 GB vs 48 GB?
**Jawaban langsung:** Pada **konteks 32K dalam INT4** (`concurrency=1`), **GPU 24 GB** ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/id/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) memuat **61 / 100** model (hingga `32.0B`), naik ke **32 GB** ([RTX 5090](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) membuka **76 / 100** model (hingga `46.7B`), dan **GPU 48 GB** ([L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/id/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) mencakup **77 / 100** di 32K dan **85 / 100** di 8K (hingga `78.0B` termasuk model kelas 70B dalam INT4).

### Kapan Anda membutuhkan GPU pusat data 80 GB, 141 GB, atau 192 GB?
**Jawaban langsung:** Satu **GPU 80 GB** ([A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) mencakup **90 / 100** model di 8K INT4 dan **85 / 100** bahkan di **128K INT4** (hingga `116.8B`). Beralih ke **141 GB** ([H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) atau **192 GB** ([B200](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) memungkinkan *serving* satu GPU untuk model MoE `235B`–`355B` dalam INT4 serta model `70B+` dalam **FP16** (hingga `78.0B` di 8K/32K dan `70.6B` di 128K pada B200).

---

## 3. Sumber Daya CloudGPU Terkait

- **Kalkulator VRAM GPU Interaktif (6 bahasa termasuk Bahasa Indonesia):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Sewa GPU untuk Inferensi LLM & vLLM:** [Inferensi LLM](https://cloudgpu.app/id/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [Hosting vLLM](https://cloudgpu.app/id/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Informasi Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus — lihat halaman harga):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time (sesuai halaman deploy):** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
