# Panduan VRAM & Deployment GPU Keluarga Lengkap Gemma 3 & Mistral / Mixtral (4B–141B MoE, 2026)

[← Kembali ke README Dataset](./README.id.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Panduan MoE VRAM](./MOE-VRAM-GUIDE.id.md) | [Pemilihan GPU Tunggal](./GPU-TIER-SELECTION-GUIDE.id.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app/id/rent-gpu`). Baik **Google Gemma 3** (4B / 12B / 27B) maupun **Mistral / Mixtral** (7B / 12B / 24B / 46.7B MoE / 123B / 141B MoE) banyak digunakan pada instance 1× GPU dan 2× GPU. Perlu diperhatikan bahwa **Gemma 3** memiliki kebutuhan KV cache lebih besar pada konteks 32K dibandingkan model Mistral berukuran serupa, sedangkan **Mixtral 8x7B** dan **Mixtral 8x22B** memuat seluruh total parameter ke dalam VRAM.

Seluruh angka di bawah ini diambil langsung dari **dataset 100 model open-weight** kami (`open_llm_vram_dataset.csv`, single-user, `Total VRAM = Bobot + KV Cache + 1.0 GB + 5% × Bobot`).

---

## 1. Matriks VRAM Gemma 3 & Mistral / Mixtral (Konteks 8K & 32K)

| Model | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP16 8K (GB) | Rekomendasi Konfigurasi GPU | Halaman VRAM Khusus |
|---|---|---|---|---|---|---|---|
| **Gemma 3 4B** | **4.32** | **7.51** | 6.58 | 9.77 | 11.09 | 1× 24GB ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [gemma-3-4b](https://cloudgpu.app/vram/gemma-3-4b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 12B** | **10.40** | **19.41** | 16.81 | 25.81 | 29.62 | 1× 24GB ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 1× 32GB ([RTX 5090](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8 32K) | [gemma-3-12b](https://cloudgpu.app/vram/gemma-3-12b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B IT** | **19.26** | **30.88** | 33.64 | 45.27 | 62.41 | 1× 24GB ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4 8K) / 1× 32GB ([RTX 5090](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4 32K) / 1× 48GB ([L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral 7B Instruct v0.3** | **5.81** | **8.81** | 9.61 | 12.61 | 17.23 | 1× 24GB ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [mistral-7b](https://cloudgpu.app/vram/mistral-7b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral NeMo 12B** | **8.65** | **12.40** | 15.06 | 18.81 | 27.87 | 1× 24GB ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4/FP8) / 1× 32GB ([RTX 5090](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP16 8K) | [mistral-nemo-12b](https://cloudgpu.app/vram/mistral-nemo-12b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Small 3.1 24B** | **14.85** | **18.60** | 27.45 | 31.20 | 52.65 | 1× 24GB ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 1× 32GB ([RTX 5090](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x7B (46.7B MoE)** | **26.52** | **29.52** | 51.04 | 54.04 | 100.07 | 1× 32GB ([RTX 5090](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 1× 80GB ([H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [mixtral-8x7b](https://cloudgpu.app/vram/mixtral-8x7b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Large 123B (2411)** | **68.33** | **76.58** | **132.90** | **141.15** | 262.05 | 1× 80GB ([H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 1× 141GB ([H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8 8K) / 1× 192GB ([B200](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8 32K) | [mistral-large-123b](https://cloudgpu.app/vram/mistral-large-123b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x22B (141B MoE)** | **76.78** | **82.03** | **150.80** | **156.05** | 298.85 | 1× 80GB ([H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4 8K) / 1× 141GB ([H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4 32K) / 1× 192GB ([B200](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. Tautan Deployment & Kalkulator

- **Kalkulator VRAM GPU Interaktif (6 bahasa):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Informasi Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app/id/rent-gpu`).*
