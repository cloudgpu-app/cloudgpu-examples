# Panduan VRAM LLM Konteks Panjang 128K: Lonjakan Memori 8K vs 128K & Kecocokan GPU Tunggal (2026)

[← Kembali ke README (ID)](./README.id.md) | [English](./LONG-CONTEXT-128K-VRAM-GUIDE.md) | [简体中文](./LONG-CONTEXT-128K-VRAM-GUIDE.zh.md) | [日本語](./LONG-CONTEXT-128K-VRAM-GUIDE.ja.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache / FP8 KV (ID)](./KV-CACHE-VRAM-GUIDE.id.md) | [Konteks Maks / GPU (ID)](./MAX-CONTEXT-BY-GPU.id.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Beralih dari **konteks 8K** ke **konteks 128K** (16× lebih banyak token) mengubah ukuran GPU secara drastis. Pada GPU 24 GB, **76 / 100** model open-weight muat pada 8K INT4—tetapi hanya **36 / 100** yang muat pada 128K INT4 dengan FP16 KV cache.

Seluruh jumlah dan angka VRAM di bawah ini diambil langsung dari **dataset 100 model open-weight** kami (`open_llm_vram_dataset.csv`), dihitung dengan rumus yang sama persis seperti [Kalkulator VRAM GPU CloudGPU](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`Total VRAM = Weights + KV Cache + 1 GB + 5% Weights`).

---

## 1. Berapa Banyak dari 100 Model yang Muat pada Konteks 128K? (Concurrency = 1, FP16 KV)

| Tier GPU Tunggal | GPU Representatif | 128K INT4 | 128K INT8 / FP8 | 128K FP16 / BF16 | Halaman Sewa CloudGPU |
|---|---|---:|---:|---:|---|
| **24 GB** | RTX 4090 / RTX 3090 | **36 / 100** | 27 / 100 | 17 / 100 | [RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 3090](https://cloudgpu.app/id/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **32 GB** | RTX 5090 | **45 / 100** | 39 / 100 | 26 / 100 | [RTX 5090](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **48 GB** | L40S / RTX 4090 48GB | **61 / 100** | 56 / 100 | 40 / 100 | [L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **80 GB** | A100 80GB / H100 | **85 / 100** | 75 / 100 | 60 / 100 | [A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **141 GB** | H200 | **90 / 100** | 88 / 100 | 77 / 100 | [H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **192 GB** | B200 | **91 / 100** | 90 / 100 | 82 / 100 | [B200](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. Lonjakan VRAM 8K → 128K untuk 11 Model Utama (Bobot INT4, Concurrency = 1, FP16 KV)

| Model | Total VRAM 8K | Total VRAM 128K | Lonjakan 8K → 128K | GPU Tunggal Min di 128K (INT4) | Halaman VRAM Khusus |
|---|---:|---:|---:|---|---|
| **Gemma 3 27B IT** | 19.26 GB | **77.39 GB** | **+58.13 GB** | 80 GB (A100 / H100) | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Llama 3.3 70B Instruct** | 40.56 GB | **78.06 GB** | **+37.50 GB** | 80 GB (A100 / H100) | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen3-32B** | 20.22 GB | **50.22 GB** | **+30.00 GB** | 80 GB (A100 / H100) | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-235B-A22B (MoE)** | 125.84 GB | **147.88 GB** | **+22.04 GB** | 192 GB (B200) | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Mistral Small 3.1 24B** | 14.85 GB | **33.60 GB** | **+18.75 GB** | 48 GB (L40S) | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Qwen3-14B** | 10.02 GB | **28.77 GB** | **+18.75 GB** | 32 GB (RTX 5090) | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Llama 3.1 8B Instruct** | 6.22 GB | **21.22 GB** | **+15.00 GB** | 24 GB (RTX 4090) | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen3-30B-A3B (MoE)** | 17.76 GB | **29.01 GB** | **+11.25 GB** | 32 GB (RTX 5090) | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **GPT-OSS-120B (MoE)** | 62.88 GB | **71.32 GB** | **+8.44 GB** | 80 GB (A100 / H100) | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **DeepSeek-R1 (671B MoE)** | 353.81 GB | **361.85 GB** | **+8.04 GB** | Multi-GPU (8× 48GB / 8× 80GB) | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Qwen 2.5 7B Instruct** | 5.43 GB | **11.99 GB** | **+6.56 GB** | 24 GB (RTX 4090) | [/vram/qwen2-5-7b](https://cloudgpu.app/vram/qwen2-5-7b) |

---

## 3. Jawaban Langsung untuk Pertanyaan Umum Konteks Panjang 128K

### Apakah satu GPU 80 GB (A100 80GB atau H100) bisa menjalankan Llama 3.3 70B pada konteks penuh 128K?
**Jawaban langsung:** Ya, pada **INT4** dengan **concurrency = 1**. **Llama 3.3 70B** membutuhkan **78.06 GB** pada 128K INT4 dengan FP16 KV cache (35.30 GB bobot + 40.00 GB KV cache + 2.76 GB overhead), yang muat ketat pada satu **GPU 80 GB** ([A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)). Mengaktifkan **FP8 KV cache** memangkas KV cache 128K menjadi separuh (dari 40.00 GB menjadi **20.00 GB**), menurunkan total VRAM menjadi **58.06 GB** dan menyisakan ~22 GB ruang cadangan.

### Mengapa Gemma 3 27B membutuhkan 77.39 GB pada konteks 128K—hampir sama dengan Llama 3.3 70B?
**Jawaban langsung:** **Gemma 3 27B IT** memiliki `62 layers × 16 KV heads × 128 head_dim`, dua kali lipat jumlah KV head per lapisan dibanding Llama 3.3 70B (`8 KV heads`). Akibatnya, berpindah dari 8K ke 128K menambah **+58.13 GB** FP16 KV cache, mendorong total VRAM INT4 dari **19.26 GB** (muat di 24 GB) menjadi **77.39 GB** (memerlukan **GPU 80 GB**).

### Apa model open-weight terbesar yang muat pada RTX 5090 32 GB di konteks 128K?
**Jawaban langsung:** Di antara model utama dalam dataset kami, **Qwen3-30B-A3B (MoE)** muat pada **29.01 GB** (INT4, 128K, FP16 KV) dan **Qwen3-14B** muat pada **28.77 GB** pada satu **32 GB [RTX 5090](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)**.

---

## 4. Sumber Daya CloudGPU Terkait

- **Kalkulator VRAM Interaktif (6 bahasa):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Sewa GPU untuk Inferensi LLM & vLLM:** [Inferensi LLM](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Hosting vLLM](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Sewa GPU (ID)](https://cloudgpu.app/id/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Informasi Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
