# Panduan Penskalaan VRAM LLM untuk Konkurensi Multi-Pengguna & Batch Size (2026)

[← Kembali ke README Bahasa Indonesia](./README.id.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Panduan KV Cache & FP8 KV](./KV-CACHE-VRAM-GUIDE.id.md) | [Solusi OOM](./VRAM-OOM-TROUBLESHOOTING-GUIDE.id.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Saat konkurensi inferensi meningkat, bobot model tetap konstan, sedangkan **VRAM KV cache bertambah secara linear** mengikuti `konkurensi × panjang konteks`. Naik dari 1 pengguna ke **4 pengguna bersamaan (concurrency = 4)** pada konteks 32K sering kali mendorong deployment melewati batas VRAM satu GPU kecuali **FP8 KV cache** (`--kv-cache-dtype fp8`) diaktifkan.

Semua angka di bawah diambil langsung dari **dataset 100 model single-user** (`open_llm_vram_dataset.csv`) dan **dataset 1.200 baris concurrency=4 FP16/FP8 KV** (`open_llm_vram_concurrency_fp8kv.csv`) dengan rumus yang dapat direproduksi: `Total VRAM = Weights + (KV Cache × Concurrency) + 1.0 GB + 5% × Weights`.

---

## 1. Perbandingan Concurrency = 1 vs Concurrency = 4 (Bobot FP8, Konteks 32K)

| Model | Total VRAM c=1 (GB) | c=4 FP16 KV (GB) | c=4 FP8 KV (GB) | Penghematan FP8 KV | Tier GPU yang Terbuka (c=4 FP8 KV) | Halaman VRAM Khusus |
|---|---|---|---|---|---|---|
| **Llama 3.1 8B** | 13.43 | 25.43 (KV: 16.0) | **17.43** (KV: 8.0) | **8.00 GB** | **1× 24GB ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | 21.54 | 36.54 (KV: 20.0) | **26.54** (KV: 10.0) | **10.00 GB** | **1× 32GB ([RTX 5090](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** | 45.27 | 91.77 (KV: 62.0) | **60.77** (KV: 31.0) | **31.00 GB** | **1× 80GB ([H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [A100](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | 43.44 | 67.44 (KV: 32.0) | **51.44** (KV: 16.0) | **16.00 GB** | **1× 80GB ([H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [A100](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** | 85.13 | 115.13 (KV: 40.0) | **95.13** (KV: 20.0) | **20.00 GB** | **1× 141GB ([H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B** | 253.62 | 271.25 (KV: 23.5) | **259.50** (KV: 11.75) | **11.75 GB** | **2× 141GB ([H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) / 2× 192GB ([B200](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MLA)** | 707.69 | 714.13 (KV: 8.58) | **709.84** (KV: 4.29) | **4.29 GB** | **8× 141GB ([H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) / 4× 192GB ([B200](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. Poin Arsitektur Utama untuk Konkurensi Produksi

- **FP8 KV cache memotong tekanan memori konkurensi hingga separuhnya:** Pada **Llama 3.1 8B**, **Qwen3-14B**, dan **Gemma 3 27B**, beralih dari FP16 KV ke FP8 KV pada `concurrency=4, 32K` menjaga masing-masing model tetap muat di satu GPU **24 GB**, **32 GB**, atau **80 GB** tanpa harus naik kelas GPU.
- **Perbedaan MLA vs GQA pada konteks 128K (`concurrency=4`, bobot FP8):** **DeepSeek-R1** menggunakan Multi-head Latent Attention (MLA), sehingga FP16 KV cache untuk 4 pengguna pada 128K hanya **34.31 GB** (`17.16 GB` dengan FP8 KV). Sebaliknya, model dense berbasis GQA seperti **Llama 3.3 70B** membutuhkan **160.0 GB** FP16 KV (`80.0 GB` FP8 KV) dan **Gemma 3 27B** membutuhkan **248.0 GB** FP16 KV (`124.0 GB` FP8 KV) pada 4× 128K.

---

## 3. Hitung Konkurensi Kustom & Deploy

- **Kalkulator VRAM GPU Interaktif (6 bahasa termasuk Bahasa Indonesia):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
