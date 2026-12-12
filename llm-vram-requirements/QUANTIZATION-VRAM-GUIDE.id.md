# Panduan VRAM Kuantisasi LLM Open-Weight: FP16 vs INT8 vs INT4 (2026)

[← Kembali ke Kartu Dataset Bahasa Indonesia](./README.id.md) | [English Version](./QUANTIZATION-VRAM-GUIDE.md) | [Kalkulator VRAM Interaktif (ID)](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

Kami adalah **tim CloudGPU** ([cloudgpu.app](https://cloudgpu.app/id/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). Panduan ini merangkum bagaimana kuantisasi bobot (**FP16/BF16 16-bit** vs **FP8/INT8 8-bit** vs **INT4/AWQ/GPTQ/Q4 4-bit**) menurunkan kebutuhan VRAM GPU dan memperluas jumlah model yang muat di GPU tunggal 24 GB / 48 GB / 80 GB, berdasarkan **Dataset 100 LLM Open-Weight** (`open_llm_vram_dataset.csv`).

---

## 1. Mengapa Kuantisasi INT4 Tidak Mengurangi Total VRAM Sebesar 75%?

Seluruh angka menggunakan rumus identik dengan [Kalkulator VRAM CloudGPU](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4):

$$\text{Total VRAM (GB)} = \underbrace{\frac{\text{Parameter} \times \text{Bit}}{8}}_{\text{Bobot}} + \text{KV Cache} + \underbrace{1.0 + 0.05 \times \text{Bobot}}_{\text{Runtime Overhead}}$$

- **Bobot** menyusut linier mengikuti bit (INT8 = 50% FP16; INT4 = 25% FP16).
- **KV Cache** tetap **tidak berubah** pada kuantisasi khusus bobot.
- **Runtime Overhead** (`1,0 GB + 5% × Bobot`) ikut menyusut tetapi memiliki batas bawah `1,0 GB`.

---

## 2. Jumlah Model (dari 100 LLM) yang Muat di 24 GB / 48 GB / 80 GB (Konteks 32K, Concurrency = 1)

| Presisi | Muat ≤ 24 GB ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | Muat ≤ 48 GB ([L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | Muat ≤ 80 GB ([A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
|---|---:|---:|---:|
| **FP16 / BF16 (16-bit)** | 35 / 100 | 52 / 100 | 73 / 100 |
| **FP8 / INT8 (8-bit)** | 49 / 100 (+14) | 75 / 100 (+23) | 77 / 100 (+4) |
| **INT4 / AWQ / GPTQ / Q4 (4-bit)** | 61 / 100 (+26 vs FP16) | 77 / 100 (+25 vs FP16) | 89 / 100 (+16 vs FP16) |

---

## 3. Perbandingan FP16 vs INT8 vs INT4 untuk 10 Model Populer (Konteks 32K, Concurrency = 1)

| Model | Parameter | FP16 / BF16 (GB) | FP8 / INT8 (GB) | INT4 / AWQ / Q4 (GB) | KV Cache (32K) | Penghematan FP16 → INT4 | Halaman VRAM Model |
|---|---:|---:|---:|---:|---:|---:|---|
| **DeepSeek-R1** | 671.0B | 1,412.24 | 707.69 | 355.42 | 2.14 GB | 1,056.82 GB (74.8%) | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Llama 3.1 405B Instruct** | 405.0B | 867.25 | 442.00 | 229.38 | 15.75 GB | 637.87 GB (73.6%) | [/vram/llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b) |
| **Qwen3-235B-A22B (MoE)** | 235.0B | 500.38 | 253.62 | 130.25 | 5.88 GB | 370.13 GB (74.0%) | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **GPT-OSS-120B (MoE)** | 116.8B | 248.53 | 125.89 | 64.57 | 2.25 GB | 183.96 GB (74.0%) | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **Llama 3.3 70B Instruct** | 70.6B | 159.26 | 85.13 | 48.06 | 10.00 GB | 111.20 GB (69.8%) | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen3-32B** | 32.8B | 77.88 | 43.44 | 26.22 | 8.00 GB | 51.66 GB (66.3%) | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Gemma 3 27B IT** | 27.4B | 74.04 | 45.27 | 30.88 | 15.50 GB | 43.16 GB (58.3%) | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Mistral Small 3.1 24B** | 24.0B | 56.40 | 31.20 | 18.60 | 5.00 GB | 37.80 GB (67.0%) | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Qwen3-14B** | 14.8B | 37.08 | 21.54 | 13.77 | 5.00 GB | 23.31 GB (62.9%) | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Llama 3.1 8B Instruct** | 8.03B | 21.86 | 13.43 | 9.22 | 4.00 GB | 12.64 GB (57.8%) | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |

---

## 4. Jawaban Langsung Pertanyaan Umum Kuantisasi

### Bisakah Llama 3.3 70B INT4 berjalan di satu GPU 48 GB?
**Pada konteks 8K: ya (40,56 GB). Pada konteks 32K: melewati 48 GB sebesar 0,06 GB (48,06 GB).** Aktifkan FP8 KV Cache, turunkan batas konteks sedikit, atau gunakan satu GPU 80 GB ([A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)).

### Bisakah Qwen3-32B INT4 atau Gemma 3 27B INT4 muat di satu RTX 4090 (24 GB)?
**Pada 8K: keduanya muat** (20,22 GB dan 19,26 GB). **Pada 32K: keduanya melebihi 24 GB** (26,22 GB dan 30,88 GB) sehingga membutuhkan RTX 5090 (32 GB) atau L40S (48 GB).

### Model 100B+ mana yang muat di satu GPU 80 GB dengan INT4?
**GPT-OSS-120B (116,8B MoE) hanya membutuhkan 64,57 GB pada INT4 @ 32K**, menyisakan 15,43 GB pada satu GPU 80 GB (A100 80GB / H100).

---

## 5. Informasi Harga & Ketersediaan CloudGPU

CloudGPU menggunakan **penagihan per menit (minimum 1 menit, penagihan berhenti saat instance dihapus)**. Lihat harga terbaru di [/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) dan ketersediaan GPU real-time di [/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4).

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
