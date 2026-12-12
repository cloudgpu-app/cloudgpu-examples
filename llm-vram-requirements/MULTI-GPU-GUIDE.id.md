# Panduan Perencanaan VRAM Multi-GPU LLM: Tensor Parallelism 2× / 4× / 8× (2026)

[← Kembali ke Kartu Dataset Bahasa Indonesia](./README.id.md) | [English Version](./MULTI-GPU-GUIDE.md) | [Kalkulator VRAM Interaktif (ID)](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

Kami adalah **tim CloudGPU** ([cloudgpu.app](https://cloudgpu.app/id/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). Seluruh angka di bawah ini diambil langsung dari dataset terbuka [`open_llm_vram_multi_gpu.csv`](./open_llm_vram_multi_gpu.csv) (`32K` konteks, `concurrency = 1`, FP16 KV Cache), menggunakan rumus yang sama dengan [Kalkulator VRAM CloudGPU](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4):

- **Bobot Model (GB)** = `Parameter (B) × Bit ÷ 8`
- **KV Cache (GB)** = rumus arsitektur GQA / MHA / MLA dari `config.json` resmi
- **Runtime Overhead (GB)** = `1,0 GB + 5% × Bobot`
- **Jumlah GPU Minimum** = konfigurasi pangkat dua terkecil (`1`, `2`, `4`, `8`; ditulis `>8` jika melebihi satu node 8-GPU)

---

## 1. Matriks Multi-GPU Model LLM Open-Weight Populer (Konteks 32K, Concurrency = 1)

| Model | Presisi | Total VRAM (GB) | RTX 4090 (24 GB) | RTX 5090 (32 GB) | L40S (48 GB) | H100 (80 GB) | H200 (141 GB) | B200 (192 GB) | Halaman VRAM Model |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **DeepSeek-R1 (671B MoE)** | FP16 / BF16 | **1412.24** | >8 | >8 | >8 | >8 | >8 | **8×** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | FP8 / INT8 | **707.69** | >8 | >8 | >8 | >8 | **8×** | **4×** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | INT4 / Q4 | **355.42** | >8 | >8 | **8×** | **8×** | **4×** | **2×** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Llama 3.1 405B** | FP16 / BF16 | **867.25** | >8 | >8 | >8 | >8 | **8×** | **8×** | [/vram/llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b) |
| **Llama 3.1 405B** | FP8 / INT8 | **442.00** | >8 | >8 | >8 | **8×** | **4×** | **4×** | [/vram/llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b) |
| **Llama 3.1 405B** | INT4 / Q4 | **229.38** | >8 | **8×** | **8×** | **4×** | **2×** | **2×** | [/vram/llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b) |
| **Qwen3-235B-A22B (MoE)** | FP16 / BF16 | **500.38** | >8 | >8 | >8 | **8×** | **4×** | **4×** | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Qwen3-235B-A22B (MoE)** | FP8 / INT8 | **253.62** | >8 | **8×** | **8×** | **4×** | **2×** | **2×** | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Qwen3-235B-A22B (MoE)** | INT4 / Q4 | **130.25** | **8×** | **8×** | **4×** | **2×** | **1×** | **1×** | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **GPT-OSS-120B (MoE)** | FP16 / BF16 | **248.53** | >8 | **8×** | **8×** | **4×** | **2×** | **2×** | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **GPT-OSS-120B (MoE)** | FP8 / INT8 | **125.89** | **8×** | **4×** | **4×** | **2×** | **1×** | **1×** | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **GPT-OSS-120B (MoE)** | INT4 / Q4 | **64.57** | **4×** | **4×** | **2×** | **1×** | **1×** | **1×** | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **Llama 3.3 70B** | FP16 / BF16 | **159.26** | **8×** | **8×** | **4×** | **2×** | **2×** | **1×** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Llama 3.3 70B** | FP8 / INT8 | **85.13** | **4×** | **4×** | **2×** | **2×** | **1×** | **1×** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Llama 3.3 70B** | INT4 / Q4 | **48.06** | **4×** | **2×** | **2×** | **1×** | **1×** | **1×** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen3-32B** | FP16 / BF16 | **77.88** | **4×** | **4×** | **2×** | **1×** | **1×** | **1×** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | FP8 / INT8 | **43.44** | **2×** | **2×** | **1×** | **1×** | **1×** | **1×** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | INT4 / Q4 | **26.22** | **2×** | **1×** | **1×** | **1×** | **1×** | **1×** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |

---

## 2. Jawaban Langsung Pertanyaan Multi-GPU Populer

### Berapa GPU yang dibutuhkan untuk menjalankan DeepSeek-R1 (671B)?
- **FP8 Native (707,69 GB @ 32K):** Membutuhkan **8× H200 (1.128 GB)** atau **4× B200 (768 GB)**. Satu node 8× H100 (640 GB) tidak cukup untuk menampung bobot FP8 + KV Cache + overhead.
- **INT4 / Q4 (355,42 GB):** Berjalan di **8× L40S (384 GB)**, **8× H100 (640 GB)**, **4× H200 (564 GB)**, atau **2× B200 (384 GB)**.
- **FP16 / BF16 (1.412,24 GB):** Membutuhkan **8× B200 (1.536 GB)**.

### Bisakah 2× RTX 4090 (48 GB) atau 2× RTX 5090 (64 GB) menjalankan Llama 3.3 70B?
- Pada **konteks 32K**, **Llama 3.3 70B INT4** membutuhkan **48,06 GB** (sedikit melewati 48 GB); turunkan konteks ke **8K** (40,56 GB) agar stabil di **2× RTX 4090**.
- Pada **2× RTX 5090 (64 GB)**, Llama 3.3 70B INT4 pada 32K masih menyisakan ~15,94 GB.

### Berapa H100 atau H200 yang dibutuhkan untuk Qwen3-235B-A22B?
- **INT4 (130,25 GB):** **1× H200 (141 GB)**, **1× B200 (192 GB)**, atau **2× H100 (160 GB)**.
- **FP8 (253,62 GB):** **4× H100 (320 GB)**, **2× H200 (282 GB)**, atau **2× B200 (384 GB)**.
- **FP16 / BF16 (500,38 GB):** **8× H100 (640 GB)**, **4× H200 (564 GB)**, atau **4× B200 (768 GB)**.

---

## 3. Informasi Harga & Ketersediaan CloudGPU

CloudGPU menggunakan **penagihan per menit (minimum 1 menit, penagihan berhenti saat instance dihapus)**. Lihat harga terbaru di [/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) dan ketersediaan GPU real-time di [/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4).

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
