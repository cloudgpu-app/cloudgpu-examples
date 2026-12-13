# Panduan Perhitungan VRAM KV Cache & Penghematan FP8 KV: GQA vs MLA (2026)

[← Kembali ke Kartu Dataset Bahasa Indonesia](./README.id.md) | [English Version](./KV-CACHE-VRAM-GUIDE.md) | [Kalkulator VRAM Interaktif (ID)](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

Kami adalah **tim CloudGPU** ([cloudgpu.app](https://cloudgpu.app/id/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). Pada konteks panjang (32K–128K) atau konkurensi tinggi, **KV Cache** sering menjadi hambatan VRAM lebih cepat daripada bobot model itu sendiri.

Seluruh angka di bawah ini diambil langsung dari **Dataset 100 LLM Open-Weight** (`open_llm_vram_concurrency_fp8kv.csv` dan `model_architecture_index.csv`), menggunakan rumus yang sama dengan [Kalkulator VRAM CloudGPU](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4).

---

## 1. Rumus KV Cache: GQA (93 Model) vs MLA (7 Model)

- **GQA:** `KV Cache (byte) = 2 × Layers × KV_Heads × Head_Dim × Context × Concurrency × Bytes_per_Element`
- **MLA:** `KV Cache (byte) = Layers × (kv_lora_rank + qk_rope_head_dim) × Context × Concurrency × Bytes_per_Element`
- **Presisi KV:** `FP16/BF16 KV` = **2 byte**; `FP8 KV` (`--kv-cache-dtype fp8` di vLLM/SGLang) = **1 byte** (memangkas VRAM KV Cache **50%**).

---

## 2. Perbandingan FP16 KV vs FP8 KV untuk 10 Model Populer (Bobot INT4, Concurrency = 4)

| Model | Arsitektur KV | Konteks | Bobot (GB) | FP16 KV (GB) | FP8 KV (GB) | Hemat FP8 (GB) | Total (FP16 KV) | Total (FP8 KV) | Halaman VRAM Model |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Gemma 3 27B IT** | GQA (62L, 16 KV) | 32K | 13.70 | 62.00 | 31.00 | **31.00** | 77.39 GB | **46.39 GB** | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Gemma 3 27B IT** | GQA (62L, 16 KV) | 128K | 13.70 | 248.00 | 124.00 | **124.00** | 263.38 GB | **139.38 GB** | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Llama 3.3 70B Instruct** | GQA (80L, 8 KV) | 32K | 35.30 | 40.00 | 20.00 | **20.00** | 78.06 GB | **58.06 GB** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Llama 3.3 70B Instruct** | GQA (80L, 8 KV) | 128K | 35.30 | 160.00 | 80.00 | **80.00** | 198.06 GB | **118.06 GB** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen3-32B** | GQA (64L, 8 KV) | 32K | 16.40 | 32.00 | 16.00 | **16.00** | 50.22 GB | **34.22 GB** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | GQA (64L, 8 KV) | 128K | 16.40 | 128.00 | 64.00 | **64.00** | 146.22 GB | **82.22 GB** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-235B-A22B (MoE)** | GQA (94L, 4 KV) | 32K | 117.50 | 23.50 | 11.75 | **11.75** | 147.88 GB | **136.12 GB** | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Mistral Small 3.1 24B** | GQA (40L, 8 KV) | 32K | 12.00 | 20.00 | 10.00 | **10.00** | 33.60 GB | **23.60 GB** | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Llama 3.1 8B Instruct** | GQA (32L, 8 KV) | 32K | 4.01 | 16.00 | 8.00 | **8.00** | 21.22 GB | **13.22 GB** | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen3-30B-A3B (MoE)** | GQA (48L, 4 KV) | 32K | 15.25 | 12.00 | 6.00 | **6.00** | 29.01 GB | **23.01 GB** | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **GPT-OSS-120B (MoE)** | GQA (36L, 8 KV, hd=64) | 32K | 58.40 | 9.00 | 4.50 | **4.50** | 71.32 GB | **66.82 GB** | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **DeepSeek-R1 (671B MoE)** | MLA (61L, 512+64) | 128K | 335.50 | 34.31 | 17.16 | **17.15** | 387.59 GB | **370.43 GB** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Kimi K2 (1T MoE)** | MLA (61L, 512+64) | 128K | 500.00 | 34.31 | 17.16 | **17.15** | 560.31 GB | **543.16 GB** | [/vram/kimi-k2](https://cloudgpu.app/vram/kimi-k2) |

---

## 3. Jawaban Langsung Pertanyaan KV Cache

### Mengapa KV Cache DeepSeek-R1 (671B) lebih kecil daripada Llama 3.3 (70B)?
DeepSeek-R1 menggunakan **MLA**, sehingga pada 128K concurrency=4 FP16 KV Cache-nya hanya **34,31 GB** (FP8 KV **17,16 GB**), dibandingkan **160,00 GB** pada Llama 3.3 70B GQA.

### Kapan FP8 KV Cache menurunkan kelas GPU yang dibutuhkan?
- **Mistral Small 3.1 24B (INT4, 32K, c=4):** turun dari **33,60 GB** ke **23,60 GB** → muat di satu **24 GB [RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)**.
- **Gemma 3 27B IT (INT4, 32K, c=4):** turun dari **77,39 GB** ke **46,39 GB** → muat di satu **48 GB [L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)**.

---

## 4. Informasi Harga & Ketersediaan CloudGPU

CloudGPU menggunakan **penagihan per menit (minimum 1 menit, penagihan berhenti saat instance dihapus)**. Lihat harga terbaru di [/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) dan ketersediaan GPU real-time di [/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4).

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
