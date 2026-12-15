# Panduan VRAM & Deployment GPU Keluarga Lengkap Llama 3 & Llama 4 (1B–405B & MoE Scout/Maverick, 2026)

[← Kembali ke README Dataset](./README.id.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Panduan MoE VRAM](./MOE-VRAM-GUIDE.id.md) | [Panduan Multi-GPU](./MULTI-GPU-GUIDE.id.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app/id/rent-gpu`). Jajaran **Meta Llama 3 & Llama 4** mencakup **model Dense (Llama 3.2 1B/3B, Llama 3.1 8B/405B, Llama 3.3 70B)** dan **model Mixture-of-Experts (MoE)** (`Llama 4 Scout 17B×16E` dengan total 109B parameter dan `Llama 4 Maverick 17B×128E` dengan total 400B parameter). Karena inferensi MoE tetap memuat **seluruh total parameter** ke dalam VRAM, pemilihan GPU mengikuti jumlah total parameter, bukan parameter aktif.

Seluruh angka di bawah ini diambil langsung dari **dataset 100 model open-weight** kami (`open_llm_vram_dataset.csv`, single-user, `Total VRAM = Bobot + KV Cache + 1.0 GB + 5% × Bobot`).

---

## 1. Matriks VRAM Llama 3 & Llama 4 (Konteks 8K & 32K)

| Model | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP16 8K (GB) | Rekomendasi Konfigurasi GPU | Halaman VRAM Khusus |
|---|---|---|---|---|---|---|---|
| **Llama 3.2 1B Instruct** | **1.90** | **2.65** | 2.55 | 3.30 | 3.85 | 1× 24GB ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [llama-3-2-1b](https://cloudgpu.app/vram/llama-3-2-1b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.2 3B Instruct** | **3.56** | **6.19** | 5.25 | 7.87 | 8.62 | 1× 24GB ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [llama-3-2-3b](https://cloudgpu.app/vram/llama-3-2-3b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 8B Instruct** | **6.22** | **9.22** | 10.43 | 13.43 | 18.86 | 1× 24GB ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B Instruct** | **40.56** | **48.06** | 77.63 | 85.13 | 151.76 | 1× 48GB ([L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4 8K) / 1× 80GB ([H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8 8K) / 1× 141GB ([H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8 32K) | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Scout (17B×16E MoE)** | **59.73** | **64.22** | **116.95** | **121.45** | 231.40 | 1× 80GB ([H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 1× 141GB ([H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [llama-4-scout](https://cloudgpu.app/vram/llama-4-scout?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Maverick (17B×128E MoE)** | **212.50** | **217.00** | **422.50** | **427.00** | 842.50 | 2× 141GB ([H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 4× 141GB ([H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) / 4× 192GB ([B200](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [llama-4-maverick](https://cloudgpu.app/vram/llama-4-maverick?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 405B Instruct** | **217.56** | **229.38** | **430.19** | **442.00** | 855.44 | 2× 141GB ([H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 4× 141GB ([H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) / 4× 192GB ([B200](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. Tautan Deployment & Kalkulator

- **Kalkulator VRAM GPU Interaktif (6 bahasa):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Informasi Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app/id/rent-gpu`).*
