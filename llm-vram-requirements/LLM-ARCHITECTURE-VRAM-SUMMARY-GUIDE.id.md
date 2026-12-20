# Panduan Ringkasan VRAM Arsitektur Dense vs MoE & GQA vs MLA (100 Model LLM Open-Weight, 2026)

[← Kembali ke README Dataset (ID)](./README.id.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Panduan MoE VRAM (ID)](./MOE-VRAM-GUIDE.id.md) | [Penskalaan KV Cache (GQA vs MLA)](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.id.md)

Kami adalah **tim CloudGPU** ([cloudgpu.app](https://cloudgpu.app/id/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). Seberapa berbeda konsumsi VRAM GPU antara model **Dense** (80 model, seluruhnya GQA) dan **Mixture-of-Experts (MoE)** (20 model: 13 GQA + 7 MLA) pada panjang konteks **8K, 32K, dan 128K**? Dari **dataset 100 model LLM open-weight** kami (`open_llm_vram_dataset.csv`), kami menyusun tabel ringkasan turunan 45 baris ([`open_llm_vram_architecture_summary.csv`](./open_llm_vram_architecture_summary.csv) / [`.jsonl`](./open_llm_vram_architecture_summary.jsonl)) yang membandingkan median total VRAM, porsi KV cache, dan jumlah model yang muat pada satu GPU **24GB, 48GB, 80GB, dan 192GB** (`Total VRAM = Bobot + KV Cache + 1,0 GB + 5% × Bobot`, concurrency=1, FP16 KV cache).

---

## 1. Perbandingan VRAM Keseluruhan: Dense (80 Model) vs MoE (20 Model)

| Arsitektur | Konteks | Presisi | Median Total VRAM (GB) | Median KV Cache (GB) | Rata-rata Porsi KV (%) | Muat 24 GB | Muat 48 GB | Muat 80 GB | Muat 192 GB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Dense (80)** | **8K** | FP16 / BF16 | 28.95 | 1.25 | 5.50% | 38 | 51 | 70 | 78 |
| **Dense (80)** | **8K** | FP8 / INT8 | 16.04 | 1.25 | 9.27% | 51 | 70 | 76 | 79 |
| **Dense (80)** | **8K** | INT4 / Q4 | 9.36 | 1.25 | 14.61% | **70** | **78** | **79** | **79** |
| **Dense (80)** | **32K** | FP16 / BF16 | 34.45 | 5.00 | 17.17% | 35 | 49 | 68 | 78 |
| **Dense (80)** | **32K** | FP8 / INT8 | 21.35 | 5.00 | 26.31% | 47 | 70 | 70 | 79 |
| **Dense (80)** | **32K** | INT4 / Q4 | 14.65 | 5.00 | 37.33% | **56** | **70** | **79** | **79** |
| **Dense (80)** | **128K** | FP16 / BF16 | 55.59 | 20.00 | 41.00% | 17 | 38 | 55 | 75 |
| **Dense (80)** | **128K** | FP8 / INT8 | 40.47 | 20.00 | 54.67% | 25 | 51 | 68 | 79 |
| **Dense (80)** | **128K** | INT4 / Q4 | 30.74 | 20.00 | **67.28%** | **33** | **54** | **76** | **79** |
| **MoE (20)** | **8K** | FP16 / BF16 | 272.85 | 0.75 | 0.50% | 0 | 3 | 5 | 7 |
| **MoE (20)** | **8K** | FP8 / INT8 | 137.50 | 0.75 | 0.98% | 3 | 6 | 7 | 11 |
| **MoE (20)** | **8K** | INT4 / Q4 | 69.83 | 0.75 | 1.88% | **6** | **7** | **11** | **13** |
| **MoE (20)** | **32K** | FP16 / BF16 | 276.31 | 3.00 | 1.94% | 0 | 3 | 5 | 7 |
| **MoE (20)** | **32K** | FP8 / INT8 | 140.97 | 3.00 | 3.72% | 2 | 5 | 7 | 11 |
| **MoE (20)** | **32K** | INT4 / Q4 | 73.30 | 3.00 | 6.88% | **5** | **7** | **10** | **12** |
| **MoE (20)** | **128K** | FP16 / BF16 | 290.19 | 12.00 | 7.10% | 0 | 2 | 5 | 7 |
| **MoE (20)** | **128K** | FP8 / INT8 | 158.25 | 12.00 | 12.67% | 2 | 5 | 7 | 11 |
| **MoE (20)** | **128K** | INT4 / Q4 | 92.62 | 12.00 | **20.98%** | **3** | **7** | **9** | **12** |

---

## 2. Rincian Konteks Panjang 128K: Dense (GQA) vs MoE (GQA) vs MoE (MLA)

| Arsitektur & Tipe KV | Jumlah Model | Presisi | Median Total VRAM (GB) | Median KV Cache (GB) | Rata-rata Porsi KV (%) | Muat 24 GB | Muat 48 GB | Muat 80 GB | Muat 192 GB |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Dense (GQA)** | 80 | INT4 / Q4 | 30.74 | 20.00 | **67.28%** | 33 | 54 | 76 | 79 |
| **MoE (GQA)** | 13 | INT4 / Q4 | 79.65 | 23.00 | **26.94%** | 1 | 5 | 7 | 10 |
| **MoE (MLA)** | 7 | INT4 / Q4 | 361.85 | **8.58** | **9.91%** | 2 | 2 | 2 | 2 |

---

## 3. Jawaban Langsung Pertanyaan VRAM Berdasarkan Arsitektur

### Mengapa KV cache mendominasi model Dense pada konteks 128K tetapi tidak pada model MoE?
**Jawaban langsung:** Karena **semua expert pada model MoE harus tetap dimuat di VRAM** (sehingga memori bobot jauh lebih besar: median **69,83 GB** dalam INT4 pada 8K dibandingkan **9,36 GB** untuk Dense), sementara **MLA (Multi-head Latent Attention)** mengompresi KV cache secara drastis. Pada konteks 128K dalam INT4, KV cache menyumbang rata-rata **67,28%** dari total VRAM untuk model Dense, dibandingkan **26,94%** untuk model MoE berbasis GQA dan hanya **9,91%** (median **8,58 GB**) untuk model MoE berbasis MLA seperti [DeepSeek-R1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) dan [DeepSeek-V3](https://cloudgpu.app/vram/deepseek-v3?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### Berapa banyak model MoE yang muat di satu GPU 24GB, 80GB, atau 192GB?
**Jawaban langsung:** Dari **20 model MoE open-weight** dalam dataset kami (konteks 32K, INT4): **5 model** muat di satu **GPU 24 GB** ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)), **7 model** muat di **48 GB** ([L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/id/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)), **10 model** muat di **80 GB** ([A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)), dan **12 model** muat di satu **GPU 192 GB** ([B200](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)). Sisa 8 model MoE skala besar memerlukan klaster multi-GPU (`4×` atau `8×` H100/H200/B200).

---

## 4. Sumber Daya CloudGPU Terkait

- **Kalkulator VRAM GPU Interaktif (6 bahasa termasuk Bahasa Indonesia):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Informasi Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus — lihat halaman harga):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time (sesuai halaman deploy):** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
