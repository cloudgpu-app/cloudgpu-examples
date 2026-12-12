# Panduan Pemilihan Kelas VRAM GPU Tunggal: 24 GB / 32 GB / 48 GB / 80 GB / 141 GB / 192 GB (2026)

[← Kembali ke Kartu Dataset Bahasa Indonesia](./README.id.md) | [English Version](./GPU-TIER-SELECTION-GUIDE.md) | [Kalkulator VRAM Interaktif (ID)](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

Kami adalah **tim CloudGPU** ([cloudgpu.app](https://cloudgpu.app/id/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). Memilih kapasitas VRAM GPU tunggal yang tepat menentukan model LLM open-weight mana yang dapat berjalan langsung tanpa *tensor parallelism* multi-GPU, serta seberapa besar ruang *KV cache* yang tersisa untuk konteks panjang.

Seluruh jumlah model dan angka VRAM di bawah ini berasal langsung dari **Dataset 100 LLM Open-Weight** (`open_llm_vram_dataset.csv`), dengan rumus yang identik dengan [Kalkulator VRAM CloudGPU](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`Total VRAM = Bobot + KV Cache + 1 GB + 5% Bobot`).

---

## 1. Berapa Banyak Model dari 100 LLM yang Muat di Setiap Kelas GPU Tunggal? (Concurrency = 1, FP16 KV)

| Kelas VRAM GPU | Contoh GPU | 8K INT4 | 8K INT8/FP8 | 8K FP16 | 32K INT4 | 32K INT8/FP8 | 32K FP16 | Halaman CloudGPU |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **24 GB** | RTX 4090 / RTX 3090 | **76 / 100** | 54 / 100 | 38 / 100 | **61 / 100** | 49 / 100 | 35 / 100 | [RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **32 GB** | RTX 5090 | **77 / 100** | 59 / 100 | 42 / 100 | **76 / 100** | 58 / 100 | 38 / 100 | [Sewa GPU](https://cloudgpu.app/id/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **48 GB** | L40S / RTX 4090 48GB | **85 / 100** | 76 / 100 | 54 / 100 | **77 / 100** | 75 / 100 | 52 / 100 | [L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **80 GB** | A100 80GB / H100 | **90 / 100** | 83 / 100 | 75 / 100 | **89 / 100** | 77 / 100 | 73 / 100 | [A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **141 GB** | H200 | **91 / 100** | 89 / 100 | 77 / 100 | **91 / 100** | 88 / 100 | 77 / 100 | [Sewa GPU](https://cloudgpu.app/id/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **192 GB** | B200 | **92 / 100** | 90 / 100 | 85 / 100 | **91 / 100** | 90 / 100 | 85 / 100 | [Sewa GPU](https://cloudgpu.app/id/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. Pemilihan GPU Tunggal untuk 9 Model Populer pada Konteks 32K (Concurrency = 1)

| Model | Total INT4 | GPU Min. INT4 | Total INT8/FP8 | GPU Min. INT8/FP8 | Total FP16/BF16 | GPU Min. FP16 | Halaman VRAM Model |
|---|---:|---|---:|---|---:|---|---|
| **Llama 3.1 8B Instruct** | 9,22 GB | 24 GB (RTX 4090) | 13,43 GB | 24 GB (RTX 4090) | 21,86 GB | 24 GB (RTX 4090) | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Mistral Small 3.1 24B** | 18,60 GB | 24 GB (RTX 4090) | 31,20 GB | 32 GB (RTX 5090) | 56,40 GB | 80 GB (A100 / H100) | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Qwen3-30B-A3B (MoE)** | 20,01 GB | 24 GB (RTX 4090) | 36,02 GB | 48 GB (L40S) | 68,05 GB | 80 GB (A100 / H100) | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **Qwen3-32B** | 26,22 GB | 32 GB (RTX 5090) | 43,44 GB | 48 GB (L40S) | 77,88 GB | 80 GB (A100 / H100) | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Gemma 3 27B IT** | 30,88 GB | 32 GB (RTX 5090) | 45,27 GB | 48 GB (L40S) | 74,04 GB | 80 GB (A100 / H100) | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Llama 3.3 70B Instruct** | 48,06 GB | 80 GB (A100 / H100)* | 85,13 GB | 141 GB (H200) | 159,26 GB | 192 GB (B200) | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen2.5-72B-Instruct** | 49,17 GB | 80 GB (A100 / H100)* | 87,34 GB | 141 GB (H200) | 163,67 GB | 192 GB (B200) | [/vram/qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b) |
| **GPT-OSS-120B (MoE)** | 64,57 GB | 80 GB (A100 / H100) | 125,89 GB | 141 GB (H200) | 248,53 GB | Multi-GPU | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **Qwen3-235B-A22B (MoE)** | 130,25 GB | 141 GB (H200) | 253,62 GB | Multi-GPU | 500,38 GB | Multi-GPU | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |

*\*Pada konteks 8K (INT4, concurrency = 1), Llama 3.3 70B (40,56 GB) dan Qwen2.5-72B (41,67 GB) keduanya muat di satu GPU 48 GB (seperti L40S / RTX 4090 48GB).*

---

## 3. Jawaban Langsung Pertanyaan Umum Pemilihan GPU

### Apa bedanya naik dari 24 GB (RTX 4090) ke 32 GB (RTX 5090)?
Pada **8K INT4**, keduanya hampir sama (76 vs 77 / 100 model). Namun pada **32K INT4**, **GPU 32 GB membuka 15 model tambahan** (**76 / 100** vs **61 / 100**), termasuk **Qwen3-32B** (26,22 GB) dan **Gemma 3 27B IT** (30,88 GB) pada konteks penuh 32K, serta **Mistral Small 3.1 24B FP8/INT8 (31,20 GB)**.

### Kapan memilih 48 GB (L40S) vs 80 GB (A100 / H100)?
- **Pilih 48 GB:** Cocok untuk model **24B–32B pada 32K INT8/FP8** (75 / 100 model muat, termasuk Qwen3-32B 43,44 GB dan Gemma 3 27B IT 45,27 GB), atau **70B–72B pada 8K INT4** (Llama 3.3 70B 40,56 GB).
- **Pilih 80 GB:** Cocok untuk **70B–72B pada 32K–128K INT4** (Llama 3.3 70B 32K hanya 48,06 GB dengan ruang paralel lega), **120B MoE INT4** (GPT-OSS-120B 64,57 GB), atau **24B–32B FP16/BF16 penuh** (73 / 100 model muat).

### GPU tunggal mana yang bisa menjalankan 70B FP8/FP16 atau 235B MoE tanpa Multi-GPU?
- **141 GB (H200):** Menjalankan **Llama 3.3 70B** (85,13 GB), **Qwen2.5-72B** (87,34 GB), dan **GPT-OSS-120B** (125,89 GB) pada **32K FP8/INT8**, serta **Qwen3-235B-A22B pada 32K INT4 (130,25 GB)**.
- **192 GB (B200):** Menjalankan **Llama 3.3 70B (159,26 GB)** dan **Qwen2.5-72B (163,67 GB)** pada **32K FP16/BF16 penuh**, serta **GLM-4.5 355B MoE pada 8K INT4 (190,25 GB)**.

---

## 4. Informasi Harga & Ketersediaan CloudGPU

CloudGPU menggunakan **penagihan per menit (minimum 1 menit, penagihan berhenti saat instance dihapus)**. Lihat harga terbaru di [/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) dan ketersediaan GPU real-time di [/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4).

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
