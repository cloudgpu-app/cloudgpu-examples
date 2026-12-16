# Panduan Multi-GPU RTX 4090 (24GB/48GB) vs RTX 5090 (32GB) LLM: Sizing Klaster 48GB–384GB (2026)

[← Kembali ke Dataset README](./README.id.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Panduan GPU Konsumen 24GB vs 32GB](./CONSUMER-GPU-24GB-32GB-LLM-GUIDE.id.md) | [Panduan Klaster 8× H100 vs H200 vs B200](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.id.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Node multi-GPU yang dibangun dengan **RTX 4090 24GB**, **RTX 5090 32GB**, dan **RTX 4090 48GB** mencakup **48 GB hingga 384 GB total VRAM**, melayani mulai dari **70B INT4/FP8** hingga **DeepSeek-R1/V3 671B dalam INT4 pada konteks 128K** (`361.85 GB` di **8× RTX 4090 48GB**).

Semua angka di bawah ini diambil langsung dari **dataset 100 model open-weight** kami (`open_llm_vram_dataset.csv`, single-user, `Total VRAM = Bobot + KV Cache + 1,0 GB + 5% × Bobot`).

---

## 1. Berapa Banyak dari 100 LLM Open-Weight yang Muat di Setiap Konfigurasi Multi-GPU 4090/5090?

| Konfigurasi Multi-GPU (Total VRAM) | INT4 / AWQ / GPTQ (8K / 32K / 128K) | FP8 / INT8 (8K / 32K / 128K) | FP16 / BF16 (8K / 32K / 128K) | Tonggak Kapasitas Utama |
|---|---|---|---|---|
| **2× RTX 4090 24GB (48 GB)** | **85 / 77 / 61** | **76 / 75 / 56** | **54 / 52 / 40** | Masuk 70B INT4 8K (`40.56 GB`) & 32B FP8 32K (`37.44 GB`) |
| **2× RTX 5090 32GB (64 GB)** | **88 / 86 / 74** | **77 / 77 / 62** | **61 / 59 / 50** | Muat 70B–72B INT4 hingga 32K (`48.06 GB`) dengan ruang ekstra |
| **4× RTX 4090 24GB / 2× RTX 4090 48GB (96 GB)** | **90 / 90 / 87** | **85 / 85 / 76** | **76 / 76 / 62** | Muat **70B–72B FP8 32K** (`85.13–87.34 GB`) & **32B FP16 32K** |
| **4× RTX 5090 32GB (128 GB)** | **91 / 90 / 90** | **88 / 88 / 85** | **77 / 77 / 76** | Muat **70B–72B FP8 128K** (`115.13–117.34 GB`) & **123B INT4 128K** |
| **8× RTX 4090 24GB / 4× RTX 4090 48GB (192 GB)** | **92 / 91 / 91** | **90 / 90 / 90** | **85 / 85 / 82** | Muat **70B–72B FP16 32K**, **123B–141B FP8 128K**, **235B INT4 128K** |
| **8× RTX 5090 32GB (256 GB)** | **95 / 94 / 93** | **91 / 91 / 90** | **88 / 88 / 88** | Muat **235B FP8 32K** (`253.62 GB`) & **355B–400B INT4 128K** |
| **8× RTX 4090 48GB (384 GB)** | **99 / 99 / 99** | **92 / 91 / 91** | **90 / 90 / 90** | Membuka **DeepSeek-R1/V3 671B INT4 128K** (`361.85 GB`) |

---

## 2. Aturan Pemilihan Cepat (Multi-GPU Konsumen / Workstation)

- **2× RTX 4090 24GB (48 GB) atau 2× RTX 5090 32GB (64 GB):** Pilihan ideal untuk **70B–72B INT4** (8K–32K) dan **32B FP8/INT8**.
- **4× RTX 4090 24GB / 2× RTX 4090 48GB (96 GB) atau 4× RTX 5090 32GB (128 GB):** Membuka **70B–72B FP8** hingga **konteks 128K** dan **Llama 4 Scout / Mistral Large 123B INT4**.
- **8× RTX 4090 24GB / 4× RTX 4090 48GB (192 GB):** Menyamai kapasitas 1× B200 (**192 GB**) untuk **70B FP16**, **123B–141B FP8 128K**, dan **Qwen3-235B-A22B INT4 128K** (`147.88 GB`).
- **8× RTX 5090 32GB (256 GB) & 8× RTX 4090 48GB (384 GB):** Membuka **355B–480B INT4** (`233–284 GB`) dan **DeepSeek-R1/V3 671B INT4 128K** (`361.85 GB`, **99/100** model di INT4).

---

## 3. Tautan Deployment & Kalkulator

- **Sewa RTX 4090 24GB:** [https://cloudgpu.app/id/rent-rtx-4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Sewa RTX 4090 48GB:** [https://cloudgpu.app/id/rent-rtx-4090-48gb](https://cloudgpu.app/id/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Sewa RTX 5090 32GB:** [https://cloudgpu.app/id/rent-rtx-5090](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Kalkulator VRAM GPU Interaktif (6 bahasa):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat dihancurkan):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Langsung:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
