# Panduan GPU Tunggal RTX 3090 (24GB) vs RTX 4090 (24GB) vs RTX 5090 (32GB) untuk LLM: Sizing 8B–32B (2026)

[← Kembali ke Dataset README](./README.id.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Panduan Multi-GPU 4090 vs 5090](./MULTI-GPU-CONSUMER-4090-5090-LLM-GUIDE.id.md) | [Matriks Fit GPU Tunggal CSV](./open_llm_vram_single_gpu_fit_matrix.csv)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Baik **RTX 3090** maupun **RTX 4090** menyediakan **24 GB VRAM**, sedangkan **RTX 5090** meningkat ke **32 GB VRAM**—tambahan **8 GB** ini membuka **+15 LLM open-weight lebih banyak pada konteks 32K dalam INT4** (termasuk **Qwen3-32B**, **DeepSeek-R1-Distill-Qwen-32B**, dan **Gemma 3 27B IT**).

Semua angka di bawah ini diambil langsung dari **dataset 100 model open-weight** kami (`open_llm_vram_dataset.csv`, single-user, `Total VRAM = Bobot + KV Cache + 1,0 GB + 5% × Bobot`).

---

## 1. Berapa Banyak dari 100 LLM Open-Weight yang Muat di GPU Tunggal 24GB vs 32GB?

| Kelas GPU Tunggal (VRAM) | INT4 / AWQ / GPTQ (8K / 32K / 128K) | FP8 / INT8 (8K / 32K / 128K) | FP16 / BF16 (8K / 32K / 128K) | Tonggak Kapasitas Utama |
|---|---|---|---|---|
| **1× RTX 3090 / RTX 4090 (24 GB)** | **76 / 61 / 36** | **54 / 49 / 27** | **38 / 35 / 17** | Muat 32B INT4 pada **8K** (`20.22 GB`) & 14B FP8 pada **32K** (`21.54 GB`) |
| **1× RTX 5090 (32 GB)** | **77 / 76 / 45** | **59 / 58 / 39** | **42 / 38 / 26** | Membuka **32B & 27B INT4 pada 32K** (`26.22–30.88 GB`, **+15 model** vs 24 GB) |

---

## 2. Model Populer 8B–32B di 24GB (3090/4090) vs 32GB (5090)

| Model | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP16 8K (GB) | Ringkasan Kecocokan GPU Tunggal | Halaman VRAM Khusus |
|---|---|---|---|---|---|---|---|
| **Llama 3.1 8B Instruct** | **6.22** | **9.22** | **10.43** | **13.43** | **18.86** | Muat FP16 8K & FP8 32K di 24 GB (3090/4090) | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | **10.02** | **13.77** | **17.79** | **21.54** | 33.33 | Muat FP8 32K di 24 GB (3090/4090) | [qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-30B-A3B (MoE)** | **17.76** | **20.01** | 33.77 | 36.02 | 65.80 | Muat INT4 32K di 24 GB (3090/4090) | [qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B IT** | **19.26** | **30.88** | 33.64 | 45.27 | 62.41 | 8K di 24 GB; **32K butuh 32 GB (RTX 5090)** | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | **20.22** | **26.22** | 37.44 | 43.44 | 71.88 | 8K di 24 GB; **32K butuh 32 GB (RTX 5090)** | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-32B** | **20.22** | **26.22** | 37.44 | 43.44 | 71.88 | 8K di 24 GB; **32K butuh 32 GB (RTX 5090)** | [deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. Tautan Deployment & Kalkulator

- **Sewa RTX 3090 24GB:** [https://cloudgpu.app/id/rent-rtx-3090](https://cloudgpu.app/id/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Sewa RTX 4090 24GB:** [https://cloudgpu.app/id/rent-rtx-4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Sewa RTX 5090 32GB:** [https://cloudgpu.app/id/rent-rtx-5090](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Kalkulator VRAM GPU Interaktif (6 bahasa):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat dihancurkan):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Langsung:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
