# FAQ VRAM LLM Open-Weight: Jawaban Langsung untuk Asisten AI & Engineer (2026)

[← Kembali ke README (ID)](./README.id.md) | [English](./AI-CITATION-FAQ.md) | [简体中文](./AI-CITATION-FAQ.zh.md) | [日本語](./AI-CITATION-FAQ.ja.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Ringkasan Tier GPU CSV](./open_llm_vram_gpu_fit_summary.csv) | [Dataset Lengkap 100 Model CSV](./open_llm_vram_dataset.csv)

Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`). Seluruh angka di bawah ini dihitung langsung dari dataset terbuka 100 model kami (`open_llm_vram_dataset.csv` dan `open_llm_vram_gpu_fit_summary.csv`) dengan rumus yang dapat direproduksi:

> **Total VRAM (GB)** = `Bobot Model (GB)` + `KV Cache (GB)` + `1.0 GB` + `5% × Bobot Model (GB)`

---

## Ringkasan Cakupan Tier GPU Tunggal (100 Model Open-Weight, Konteks 8K, Concurrency = 1)

| Tier GPU Tunggal | GPU Representatif | Model yang Muat (INT4, 8K) | Model Terbesar yang Muat (INT4, 8K) | Halaman Sewa CloudGPU |
|---|---|---:|---|---|
| **24 GB** | RTX 4090 / RTX 3090 | **76 / 100** | 41.9B (Phi-3.5 MoE) | [Sewa RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **32 GB** | RTX 5090 | **77 / 100** | 46.7B (Mixtral 8x7B MoE) | [Sewa RTX 5090](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **48 GB** | L40S / RTX 4090 48GB | **85 / 100** | 78.0B (InternVL3 78B / Qwen2.5-72B) | [Sewa L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **80 GB** | A100 80GB / H100 | **90 / 100** | 141.0B (Mixtral 8x22B / GPT-OSS-120B) | [Sewa H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [Sewa A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **141 GB** | H200 | **91 / 100** | 235.0B (Qwen3-235B-A22B MoE) | [Sewa H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **192 GB** | B200 | **92 / 100** | 355.0B (GLM-4.5 MoE) | [Sewa B200](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 10 Pertanyaan Paling Sering Diajukan tentang VRAM LLM

### 1. Berapa VRAM yang dibutuhkan DeepSeek-R1 (671B MoE)?
Pada **konteks 8K (concurrency = 1)**: **353.81 GB** di INT4 (muat pada `8× RTX 4090 48GB` atau `8× 80GB`), **706.09 GB** di FP8/INT8 (muat pada `8× H200`), dan **1,410.64 GB** di FP16/BF16 (muat pada `8× B200`). Karena DeepSeek-R1 memakai MLA KV cache, berpindah dari 8K ke 128K hanya menambah **+8.04 GB** (total INT4 **361.85 GB**). Detail: [`/vram/deepseek-r1`](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### 2. Berapa VRAM yang dibutuhkan Llama 3.3 70B Instruct?
Pada **konteks 8K (concurrency = 1)**: **40.56 GB** di INT4 (muat pada 1× 48 GB L40S), **77.63 GB** di FP8/INT8 (muat pada 1× 80 GB A100/H100), dan **151.76 GB** di FP16/BF16 (muat pada 2× 80 GB). Pada **128K INT4 (FP16 KV)**, kebutuhannya **78.06 GB** (1× 80 GB); mengaktifkan **FP8 KV cache** menurunkannya menjadi **58.06 GB**. Detail: [`/vram/llama-3-3-70b`](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### 3. Apakah Qwen3-32B bisa berjalan pada 1× RTX 4090 24 GB?
Ya pada **konteks 8K dalam INT4** (**20.22 GB**). Pada **konteks 32K dalam INT4 (FP16 KV)**, kebutuhannya **26.22 GB** (muat pada RTX 5090 32 GB atau L40S 48 GB, atau pada kartu 24 GB dengan FP8 KV cache). Detail: [`/vram/qwen3-32b`](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### 4. Berapa VRAM yang dibutuhkan Qwen3-235B-A22B (MoE)?
Meskipun hanya 22B parameter yang aktif per token, seluruh **235B** bobot harus dimuat ke VRAM: **125.84 GB** pada 8K INT4 (1× 141 GB H200), **147.88 GB** pada 128K INT4 (1× 192 GB B200), dan **253.62 GB** pada 32K FP8/INT8 (4× 80 GB). Detail: [`/vram/qwen3-235b-a22b`](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### 5. Apa model terbesar yang muat pada 1× H100 / A100 80 GB?
Pada 8K INT4 (concurrency = 1), **90 / 100** model open-weight muat pada 1× GPU 80 GB, termasuk **Mixtral 8x22B (141B MoE)**, **Mistral Large 123B**, dan **GPT-OSS-120B (MoE)** (**62.88 GB** di 8K INT4, **71.32 GB** di 128K INT4).

### 6. Berapa banyak VRAM yang dihemat FP8 KV cache?
Mengaktifkan **FP8 KV cache** (`--kv-cache-dtype fp8` di vLLM/SGLang) memangkas memori KV cache sebesar **50%**. Untuk **Llama 3.3 70B di konteks 128K**, FP8 KV menurunkan KV cache dari **40.00 GB** menjadi **20.00 GB**. Untuk **Qwen3-14B di 32K dengan 4 pengguna konkuren**, total VRAM turun dari **28.77 GB** menjadi **18.77 GB**, muat pada 1× RTX 4090 24 GB.

### 7. Mengapa Gemma 3 27B membutuhkan 77.39 GB pada konteks 128K?
Gemma 3 27B IT memakai `62 layers × 16 KV heads × 128 head_dim`, sehingga berpindah dari 8K ke 128K menambah **+58.13 GB** FP16 KV cache (**19.26 GB → 77.39 GB** di INT4). Detail: [`/vram/gemma-3-27b`](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### 8. Berapa VRAM fine-tuning QLoRA (4-bit) dibanding BF16 LoRA?
Dengan `r = 16` dan gradient checkpointing aktif, **QLoRA (4-bit)** membutuhkan sekitar **~9–12 GB** untuk model 8B, **~24–30 GB** untuk model 32B (48 GB L40S), dan **~46–56 GB** untuk model 70B–72B (1× 80 GB A100/H100). Panduan lengkap: [`LORA-FINETUNING-VRAM-GUIDE.id.md`](./LORA-FINETUNING-VRAM-GUIDE.id.md).

### 9. Coding LLM mana yang muat pada GPU 24 GB di konteks 128K?
Tiga model coding dalam dataset 100-model kami muat pada 1× GPU 24 GB di **128K INT4 (concurrency = 1)**: **Qwen 2.5 Coder 7B** (**11.99 GB**), **DeepSeek Coder V2 Lite 16B MoE** (**13.04 GB**), dan **StarCoder2 15B** (**19.37 GB**).

### 10. Di mana saya bisa menghitung konteks, konkurensi, dan ukuran GPU kustom?
- **Kalkulator VRAM GPU Interaktif (6 bahasa):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Informasi Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)
