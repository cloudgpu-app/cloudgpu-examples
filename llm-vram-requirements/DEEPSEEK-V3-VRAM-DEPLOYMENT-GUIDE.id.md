# Panduan VRAM DeepSeek-V3 & DeepSeek-V3.1 (671B MoE) + V2-Lite: MLA & Ukuran Klaster (2026)

[← Kembali ke README Dataset](./README.id.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Panduan Keluarga DeepSeek-R1](./DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.id.md) | [Panduan Klaster 8× H100 vs H200 vs B200](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.id.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). **DeepSeek-V3** dan **DeepSeek-V3.1** (`671B` total parameter MoE) berbagi arsitektur Multi-head Latent Attention (MLA) yang menjaga *KV cache* single-user hanya **0.54 GB pada 8K** dan **8.58 GB pada 128K**. Hasilnya, kedua model ini muat pada **8× RTX 4090 48GB (384 GB)** dalam INT4 (`353.81–361.85 GB`), **8× H200 (1,128 GB)** dalam FP8 native (`706.09–714.13 GB`), dan **8× B200 (1,536 GB)** dalam FP16/BF16 (`1,410.64–1,418.68 GB`).

Semua angka di bawah ini diambil langsung dari **dataset 100 model LLM open-weight** kami (`open_llm_vram_dataset.csv`, single-user, `Total VRAM = Bobot + KV Cache + 1.0 GB + 5% × Bobot`).

---

## 1. Kebutuhan VRAM DeepSeek-V3 & DeepSeek-V3.1 (671B MoE, MLA)

| Presisi | Konteks | Bobot (GB) | KV Cache (GB) | Overhead (GB) | Total VRAM (GB) | Rekomendasi Konfigurasi GPU |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4 (4-bit)** | 8K | 335.50 | 0.54 | 17.78 | **353.81** | `8× RTX 4090 48GB` / `8× A100 80GB` / `4× H200 141GB` |
| **INT4 / Q4 (4-bit)** | 32K | 335.50 | 2.14 | 17.78 | **355.42** | `8× RTX 4090 48GB` / `8× A100 80GB` / `4× H200 141GB` |
| **INT4 / Q4 (4-bit)** | 128K | 335.50 | 8.58 | 17.78 | **361.85** | `8× RTX 4090 48GB` / `8× A100 80GB` / `4× H200 141GB` |
| **FP8 / INT8 (8-bit)** | 8K | 671.00 | 0.54 | 34.55 | **706.09** | `8× H200 141GB` / `4× B200 192GB` |
| **FP8 / INT8 (8-bit)** | 32K | 671.00 | 2.14 | 34.55 | **707.69** | `8× H200 141GB` / `4× B200 192GB` |
| **FP8 / INT8 (8-bit)** | 128K | 671.00 | 8.58 | 34.55 | **714.13** | `8× H200 141GB` / `4× B200 192GB` |
| **FP16 / BF16 (16-bit)** | 8K | 1,342.00 | 0.54 | 68.10 | **1,410.64** | `8× B200 192GB` |
| **FP16 / BF16 (16-bit)** | 32K | 1,342.00 | 2.14 | 68.10 | **1,412.24** | `8× B200 192GB` |
| **FP16 / BF16 (16-bit)** | 128K | 1,342.00 | 8.58 | 68.10 | **1,418.68** | `8× B200 192GB` |

- **Halaman VRAM Khusus:** [deepseek-v3](https://cloudgpu.app/vram/deepseek-v3?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [deepseek-v3-1](https://cloudgpu.app/vram/deepseek-v3-1?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 2. Kebutuhan VRAM GPU Tunggal DeepSeek-V2-Lite (15.7B MoE, MLA)

| Presisi | Konteks | Bobot (GB) | KV Cache (GB) | Overhead (GB) | Total VRAM (GB) | Rekomendasi Konfigurasi GPU |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4 (4-bit)** | 8K / 32K / 128K | 7.85 | 0.24 / 0.95 / 3.80 | 1.39 | **9.48 / 10.19 / 13.04** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **FP8 / INT8 (8-bit)** | 8K / 32K / 128K | 15.70 | 0.24 / 0.95 / 3.80 | 1.79 | **17.72 / 18.43 / 21.28** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **FP16 / BF16 (16-bit)** | 8K / 32K / 128K | 31.40 | 0.24 / 0.95 / 3.80 | 2.57 | **34.21 / 34.92 / 37.77** | `1× L40S 48GB` / `1× RTX 4090 48GB` |

- **Halaman VRAM Khusus:** [deepseek-v2-lite](https://cloudgpu.app/vram/deepseek-v2-lite?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 3. Tautan Deployment & Kalkulator

- **Sewa Klaster H200 / B200 / A100:** [H200 141GB](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 192GB](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Sewa RTX 4090 48GB / L40S / RTX 3090:** [RTX 4090 48GB](https://cloudgpu.app/id/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S 48GB](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 3090](https://cloudgpu.app/id/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Kalkulator VRAM GPU Interaktif (6 bahasa):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
