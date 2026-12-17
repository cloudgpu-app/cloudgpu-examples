# Panduan VRAM GLM-4.5 (355B MoE) & Kimi K2 (1T MoE): Presisi, Konteks & Ukuran Klaster (2026)

[← Kembali ke README Dataset](./README.id.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Panduan MoE VRAM](./MOE-VRAM-GUIDE.id.md) | [Panduan Klaster 8× H100 vs H200 vs B200](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.id.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). **GLM-4.5 (355B MoE, GQA)** dan **Kimi K2 (1T MoE, MLA)** merupakan dua model Mixture-of-Experts open-weight berskala besar dengan profil memori berbeda: **GLM-4.5** muat pada **8× RTX 5090 (256 GB)** dalam INT4 hingga 128K (`233.38 GB`) dan **8× A100/H100 (640 GB)** dalam FP8 hingga 128K (`419.75 GB`), sedangkan **Kimi K2** menggunakan Multi-head Latent Attention (MLA) sehingga *KV cache*-nya tetap hanya **8.58 GB pada 128K**, muat pada **8× A100/H100 (640 GB)** dalam INT4 (`534.58 GB`) dan **8× H200 (1,128 GB)** dalam FP8 (`1,059.58 GB`).

Semua angka di bawah ini diambil langsung dari **dataset 100 model LLM open-weight** kami (`open_llm_vram_dataset.csv`, single-user, `Total VRAM = Bobot + KV Cache + 1.0 GB + 5% × Bobot`).

---

## 1. Kebutuhan VRAM GLM-4.5 (355B MoE)

| Presisi | Konteks | Bobot (GB) | KV Cache (GB) | Overhead (GB) | Total VRAM (GB) | Rekomendasi Konfigurasi GPU |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4 (4-bit)** | 8K | 177.50 | 2.88 | 9.88 | **190.25** | `1× B200 192GB` / `8× RTX 3090` / `4× A100 80GB` |
| **INT4 / Q4 (4-bit)** | 32K | 177.50 | 11.50 | 9.88 | **198.88** | `8× RTX 5090` / `4× A100 80GB` / `2× H200 141GB` |
| **INT4 / Q4 (4-bit)** | 128K | 177.50 | 46.00 | 9.88 | **233.38** | `8× RTX 5090` / `4× A100 80GB` / `2× H200 141GB` |
| **FP8 / INT8 (8-bit)** | 8K | 355.00 | 2.88 | 18.75 | **376.62** | `8× RTX 4090 48GB` / `8× A100 80GB` / `4× H200 141GB` |
| **FP8 / INT8 (8-bit)** | 32K | 355.00 | 11.50 | 18.75 | **385.25** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **FP8 / INT8 (8-bit)** | 128K | 355.00 | 46.00 | 18.75 | **419.75** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **FP16 / BF16 (16-bit)** | 8K | 710.00 | 2.88 | 36.50 | **749.38** | `8× H200 141GB` / `4× B200 192GB` |
| **FP16 / BF16 (16-bit)** | 32K | 710.00 | 11.50 | 36.50 | **758.00** | `8× H200 141GB` / `4× B200 192GB` |
| **FP16 / BF16 (16-bit)** | 128K | 710.00 | 46.00 | 36.50 | **792.50** | `8× H200 141GB` / `8× B200 192GB` |

- **Halaman VRAM Khusus:** [https://cloudgpu.app/vram/glm-4-5](https://cloudgpu.app/vram/glm-4-5?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 2. Kebutuhan VRAM Kimi K2 (1T MoE, MLA)

| Presisi | Konteks | Bobot (GB) | KV Cache (GB) | Overhead (GB) | Total VRAM (GB) | Rekomendasi Konfigurasi GPU |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4 (4-bit)** | 8K | 500.00 | 0.54 | 26.00 | **526.54** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **INT4 / Q4 (4-bit)** | 32K | 500.00 | 2.14 | 26.00 | **528.14** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **INT4 / Q4 (4-bit)** | 128K | 500.00 | 8.58 | 26.00 | **534.58** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **FP8 / INT8 (8-bit)** | 8K | 1,000.00 | 0.54 | 51.00 | **1,051.54** | `8× H200 141GB` / `8× B200 192GB` |
| **FP8 / INT8 (8-bit)** | 32K | 1,000.00 | 2.14 | 51.00 | **1,053.14** | `8× H200 141GB` / `8× B200 192GB` |
| **FP8 / INT8 (8-bit)** | 128K | 1,000.00 | 8.58 | 51.00 | **1,059.58** | `8× H200 141GB` / `8× B200 192GB` |
| **FP16 / BF16 (16-bit)** | 8K | 2,000.00 | 0.54 | 101.00 | **2,101.54** | Multi-node (`2× 8× H200` / `2× 8× B200`) |
| **FP16 / BF16 (16-bit)** | 32K | 2,000.00 | 2.14 | 101.00 | **2,103.14** | Multi-node (`2× 8× H200` / `2× 8× B200`) |
| **FP16 / BF16 (16-bit)** | 128K | 2,000.00 | 8.58 | 101.00 | **2,109.58** | Multi-node (`2× 8× H200` / `2× 8× B200`) |

- **Halaman VRAM Khusus:** [https://cloudgpu.app/vram/kimi-k2](https://cloudgpu.app/vram/kimi-k2?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 3. Tautan Deployment & Kalkulator

- **Sewa Klaster A100 / H100 / H200 / B200:** [A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 80GB](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 141GB](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 192GB](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Sewa Multi-GPU RTX 4090 48GB / RTX 5090:** [RTX 4090 48GB](https://cloudgpu.app/id/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Kalkulator VRAM GPU Interaktif (6 bahasa):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
