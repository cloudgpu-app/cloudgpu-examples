# Panduan Sizing GPU Data Center: H100 (80GB) vs H200 (141GB) vs B200 (192GB) untuk LLM Open-Weight (2026)

[← Kembali ke README Dataset (ID)](./README.id.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Tensor Parallelism TP (ID)](./MULTI-GPU-TENSOR-PARALLELISM-GUIDE.id.md) | [Perbandingan Model Unggulan (ID)](./FLAGSHIP-LLM-VRAM-COMPARISON.id.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Tim engineering yang men-deploy LLM open-weight kelas 70B–671B sering membandingkan kapasitas satu kartu maupun multi-GPU pada kelas **80 GB ([H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4))**, **141 GB ([H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4))**, dan **192 GB ([B200](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4))**.

Seluruh angka di bawah ini berasal langsung dari **dataset 100 model LLM open-weight** kami (`open_llm_vram_dataset.csv`) dan **ringkasan kecocokan kelas GPU** (`open_llm_vram_gpu_fit_summary.csv`, concurrency = 1) menggunakan rumus yang dapat direproduksi: `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`.

---

## 1. Cakupan 100 Model pada 1 GPU: 80GB vs 141GB vs 192GB

| Kelas GPU | INT4 (8K / 32K / 128K) | FP8 / INT8 (8K / 32K / 128K) | FP16 / BF16 (8K / 32K / 128K) |
|---|---|---|---|
| **80 GB (A100 / H100)** | 90 / 89 / 85 | 83 / 77 / 75 | 75 / 73 / 60 |
| **141 GB (H200)** | 91 / 91 / 90 | 89 / 88 / 88 | 77 / 77 / 77 |
| **192 GB (B200)** | **92 / 91 / 91** | **90 / 90 / 90** | **85 / 85 / 82** |

---

## 2. Apa yang Dibuka Setiap Kelas pada 1 GPU (Tanpa Tensor Parallelism)

- **80 GB ([A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)):**
  - Menjalankan **Llama 3.3 70B** pada **FP8 8K** (**77.63 GB**) atau **INT4 128K** (**78.06 GB**).
  - Menjalankan **Gemma 3 27B** pada **FP16 32K** (**74.04 GB**) atau **INT4 128K** (**77.39 GB**).
- **141 GB ([H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)):**
  - Membuka **+11 model pada 32K FP8** (`77 → 88`) dan **+17 model pada 128K FP16** (`60 → 77`) dibanding 80 GB.
  - Menjalankan **Llama 3.3 70B FP8 pada 128K penuh** (**115.13 GB**) dan **Qwen3-235B-A22B INT4 hingga 32K** (**130.25 GB**) pada **1× GPU**.
- **192 GB ([B200](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)):**
  - Membuka **+22 model pada 128K FP16** (`60 → 82`) dibanding 80 GB.
  - Menjalankan **Llama 3.3 70B FP16 pada 128K penuh** (**189.26 GB**) dan **Qwen3-235B-A22B INT4 pada 128K penuh** (**147.88 GB**) pada **1× GPU**.
  - Memangkas jumlah kartu multi-GPU hingga setengahnya untuk **DeepSeek-R1 671B**: **2× B200** untuk INT4 (355.42 GB pada 32K) dan **4× B200** untuk FP8 (707.69 GB pada 32K).

---

## 3. Rencanakan Deploy GPU Data Center Anda

- **Kalkulator VRAM GPU Interaktif (6 bahasa termasuk Bahasa Indonesia):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Kelas GPU Data Center:** [A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 (80GB)](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 (141GB)](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 (192GB)](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
