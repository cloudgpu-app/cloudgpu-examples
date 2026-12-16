# Panduan GPU Datacenter 2× & 4× untuk LLM: Sizing A100 / H100 / H200 / B200 (160GB–768GB) (2026)

[← Kembali ke Dataset README](./README.id.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Panduan Klaster 8× H100 vs H200 vs B200](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.id.md) | [Matriks Fit Multi-GPU CSV](./open_llm_vram_multi_gpu_fit_matrix.csv)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Banyak deployment LLM produksi tidak memerlukan satu node 8-GPU penuh: **konfigurasi GPU datacenter 2× dan 4×** (**160 GB hingga 768 GB total VRAM**) mencakup **91% hingga 100%** LLM open-weight dalam INT4/FP8—termasuk **DeepSeek-R1/V3 671B dalam FP8 pada konteks 128K (`714.13 GB`) hanya dengan 4× B200 (768 GB)**.

Semua angka di bawah ini diambil langsung dari **dataset 100 model open-weight** kami (`open_llm_vram_dataset.csv` dan `open_llm_vram_multi_gpu_fit_matrix.csv`, single-user, `Total VRAM = Bobot + KV Cache + 1,0 GB + 5% × Bobot`).

---

## 1. Berapa Banyak dari 100 LLM Open-Weight yang Muat di Kelas GPU Datacenter 2× & 4×?

| Konfigurasi (Total VRAM) | INT4 / AWQ / GPTQ (8K / 32K / 128K) | FP8 / INT8 (8K / 32K / 128K) | FP16 / BF16 (8K / 32K / 128K) | Tonggak Kapasitas Utama |
|---|---|---|---|---|
| **2× A100 / 2× H100 80GB (160 GB)** | **91 / 91 / 91** | **90 / 90 / 88** | **84 / 82 / 77** | Muat **70B FP16 32K** (`159.26 GB`) & **123B–141B FP8 32K** |
| **2× H200 141GB (282 GB)** | **95 / 95 / 94** | **91 / 91 / 91** | **89 / 89 / 88** | Muat **Qwen3-235B-A22B FP8 128K** (`271.25 GB`) & **405B INT4 128K** |
| **4× A100 / 4× H100 80GB (320 GB)** | **95 / 95 / 95** | **91 / 91 / 91** | **90 / 90 / 89** | Muat **480B INT4 128K** (`284.00 GB`) & **141B FP16 32K** (`304.10 GB`) |
| **2× B200 192GB (384 GB)** | **99 / 99 / 99** | **92 / 91 / 91** | **90 / 90 / 90** | Membuka **DeepSeek-R1/V3 671B INT4 128K** (`361.85 GB`) pada 2 GPU |
| **4× H200 141GB (564 GB)** | **100 / 100 / 100** | **95 / 95 / 95** | **91 / 91 / 91** | Muat **100/100 INT4 128K** (termasuk 1T Kimi K2) & **480B FP8 128K** |
| **4× B200 192GB (768 GB)** | **100 / 100 / 100** | **99 / 99 / 99** | **92 / 92 / 91** | Membuka **DeepSeek-R1/V3 671B FP8 128K** (`714.13 GB`) pada 4 GPU |

---

## 2. Aturan Pemilihan Cepat (Node Datacenter TP=2 / TP=4)

- **2× A100 / 2× H100 (160 GB):** Cocok untuk **70B FP16** (hingga 32K) dan **123B–141B FP8** (hingga 32K).
- **2× H200 (282 GB) atau 4× A100 / 4× H100 (320 GB):** Membuka **Qwen3-235B-A22B FP8 128K** (`271.25 GB`) serta **Llama 3.1 405B / Qwen3-Coder-480B INT4 128K**.
- **2× B200 (384 GB):** Menjalankan **DeepSeek-R1/V3 671B INT4 128K** (`361.85 GB`) hanya dengan **2 GPU** (**99/100** model di INT4).
- **4× H200 (564 GB):** Mencapai **100/100 model di INT4 128K** (termasuk **Kimi K2 1T MoE** di `534.58 GB`) dan **95/100 di FP8 128K** (hingga 480B).
- **4× B200 (768 GB):** Mencapai **99/100 model di FP8 128K**, menjalankan **DeepSeek-R1/V3 671B FP8 128K** (`714.13 GB`) pada setengah node 8-GPU.

---

## 3. Tautan Deployment & Kalkulator

- **Sewa A100 80GB:** [https://cloudgpu.app/id/rent-a100-80gb](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Sewa H100 80GB:** [https://cloudgpu.app/id/rent-h100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Sewa H200 141GB:** [https://cloudgpu.app/id/rent-h200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Sewa B200 192GB:** [https://cloudgpu.app/id/rent-b200](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Kalkulator VRAM GPU Interaktif (6 bahasa):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat dihancurkan):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Langsung:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
