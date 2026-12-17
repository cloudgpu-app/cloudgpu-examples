# Panduan LLM GPU Tunggal 48GB: RTX 4090 48GB vs L40S 48GB (Ukuran VRAM 32B FP8 & 70B INT4, 2026)

[← Kembali ke README Dataset](./README.id.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Panduan GPU Tunggal 3090 vs 4090 vs 5090](./SINGLE-GPU-RTX-3090-4090-5090-LLM-GUIDE.id.md) | [Panduan GPU Tunggal 80GB A100 vs H100](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.id.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Satu unit **GPU 48 GB**—baik **RTX 4090 48GB** maupun **L40S 48GB**—merupakan kelas kartu tunggal tingkat awal untuk menjalankan **model 27B–32B dalam FP8 pada konteks 32K** (`36.02–45.27 GB`) dan **model 70B–72B dalam INT4 pada konteks 8K** (`40.56–41.67 GB`).

Semua angka di bawah ini diambil langsung dari **dataset 100 model LLM open-weight** kami (`open_llm_vram_dataset.csv`, single-user, `Total VRAM = Bobot + KV Cache + 1.0 GB + 5% × Bobot`).

---

## 1. Berapa Banyak dari 100 LLM Open-Weight yang Muat di 1× GPU 48GB?

| Presisi | Konteks 8K (≤ 48 GB) | Konteks 32K (≤ 48 GB) | Konteks 128K (≤ 48 GB) | Selisih vs 1× 32GB RTX 5090 (8K / 32K) |
|---|---|---|---|---|
| **INT4 / AWQ / GPTQ (4-bit)** | **85 / 100** | **77 / 100** | **61 / 100** | +8 model / +1 model |
| **FP8 / INT8 (8-bit)** | **76 / 100** | **75 / 100** | **56 / 100** | **+17 model / +17 model** |
| **FP16 / BF16 (16-bit)** | **54 / 100** | **52 / 100** | **40 / 100** | +12 model / +14 model |

---

## 2. Model Representatif 27B–72B yang Terbuka di 1× GPU 48GB

| Model | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | Ringkasan Kecocokan GPU Tunggal 48GB | Halaman VRAM Khusus |
|---|---|---|---|---|---|---|
| **Gemma 3 27B IT** | **19.26** | **30.88** | **33.64** | **45.27** | Muat **FP8 hingga 32K** pada 1× 48GB | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-30B-A3B (MoE)** | **17.76** | **20.01** | **33.77** | **36.02** | Muat **FP8 hingga 32K** dengan sisa ~12 GB | [qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | **20.22** | **26.22** | **37.44** | **43.44** | Muat **FP8 hingga 32K** pada 1× 48GB | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-32B** | **20.22** | **26.22** | **37.44** | **43.44** | Muat **FP8 hingga 32K** pada 1× 48GB | [deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B Instruct** | **40.56** | 48.06 | 77.63 | 85.13 | Muat **INT4 8K** pada 1× 48GB (32K butuh 80GB atau FP8 KV) | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B-Instruct** | **41.67** | 49.17 | 79.84 | 87.34 | Muat **INT4 8K** pada 1× 48GB (32K butuh 80GB atau FP8 KV) | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. Tautan Deployment & Kalkulator

- **Sewa RTX 4090 48GB:** [https://cloudgpu.app/id/rent-rtx-4090-48gb](https://cloudgpu.app/id/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Sewa L40S 48GB:** [https://cloudgpu.app/id/rent-l40s](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Kalkulator VRAM GPU Interaktif (6 bahasa):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
