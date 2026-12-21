# Panduan Ringkasan Cakupan VRAM Klaster Multi-GPU (2× / 4× / 8× pada 100 Model LLM Open-Weight, 2026)

[← Kembali ke README Dataset (ID)](./README.id.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Panduan Multi-GPU (ID)](./MULTI-GPU-GUIDE.id.md) | [Klaster 8× H100 vs H200 vs B200 (ID)](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.id.md)

Kami adalah **tim CloudGPU** ([cloudgpu.app](https://cloudgpu.app/id/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). Berapa banyak model LLM open-weight tambahan yang dapat dijalankan saat meningkatkan skala dari 1 GPU ke **2×, 4×, atau 8× GPU**? Dari **dataset 100 model LLM open-weight** kami (`open_llm_vram_dataset.csv`), kami menyusun tabel ringkasan turunan 54 baris ([`open_llm_vram_multi_gpu_summary.csv`](./open_llm_vram_multi_gpu_summary.csv) / [`.jsonl`](./open_llm_vram_multi_gpu_summary.jsonl)) yang mengukur cakupan model, jumlah model baru yang terbuka dibanding 1× GPU, dan median sisa VRAM (*headroom*) pada **konteks 32K** (`Total VRAM = Bobot + KV Cache + 1,0 GB + 5% × Bobot`, concurrency=1, FP16 KV cache).

---

## 1. Ringkasan Cakupan Multi-GPU INT4 / Q4 (Konteks 32K, 100 Model)

| Jenis GPU | Klaster | Total VRAM (GB) | Muat 1× GPU | Muat Klaster | Tambahan vs 1× | Median Sisa VRAM (GB) |
|---|---|---:|---:|---:|---:|---:|
| **RTX 4090 (24 GB)** | **2×** | 48 | 61 | **77** | +16 | 35.60 |
| **RTX 4090 (24 GB)** | **4×** | 96 | 61 | **90** | +29 | 81.24 |
| **RTX 4090 (24 GB)** | **8×** | 192 | 61 | **91** | +30 | 177.23 |
| **RTX 5090 (32 GB)** | **2×** | 64 | 76 | **86** | +10 | 49.35 |
| **RTX 5090 (32 GB)** | **4×** | 128 | 76 | **90** | +14 | 113.24 |
| **RTX 5090 (32 GB)** | **8×** | 256 | 76 | **94** | +18 | 241.04 |
| **L40S / RTX 4090 48GB** | **2×** | 96 | 77 | **90** | +13 | 81.24 |
| **L40S / RTX 4090 48GB** | **4×** | 192 | 77 | **91** | +14 | 177.23 |
| **L40S / RTX 4090 48GB** | **8×** | 384 | 77 | **99** | +22 | 367.67 |
| **A100 / H100 (80 GB)** | **2×** | 160 | 89 | **91** | +2 | 145.23 |
| **A100 / H100 (80 GB)** | **4×** | 320 | 89 | **95** | +6 | 305.03 |
| **A100 / H100 (80 GB)** | **8×** | 640 | 89 | **100** | +11 | 623.11 |
| **H200 (141 GB)** | **2×** | 282 | 91 | **95** | +4 | 267.03 |
| **H200 (141 GB)** | **4×** | 564 | 91 | **100** | +9 | 547.11 |
| **H200 (141 GB)** | **8×** | 1,128 | 91 | **100** | +9 | 1,111.11 |
| **B200 (192 GB)** | **2×** | 384 | 91 | **99** | +8 | 367.67 |
| **B200 (192 GB)** | **4×** | 768 | 91 | **100** | +9 | 751.11 |
| **B200 (192 GB)** | **8×** | 1,536 | 91 | **100** | +9 | 1,519.11 |

---

## 2. Perbandingan Klaster 8× Data Center di Semua Presisi (Konteks 32K)

| Klaster 8× | Total VRAM (GB) | Muat FP16 / BF16 | Muat FP8 / INT8 | Muat INT4 / Q4 |
|---|---:|---:|---:|---:|
| **8× A100 / H100 (80 GB)** | 640 | 91 / 100 | 95 / 100 | **100 / 100** |
| **8× H200 (141 GB)** | 1,128 | 95 / 100 | **100 / 100** | **100 / 100** |
| **8× B200 (192 GB)** | 1,536 | **99 / 100** | **100 / 100** | **100 / 100** |

---

## 3. Jawaban Langsung Pertanyaan Ukuran Klaster Multi-GPU

### Klaster multi-GPU terkecil apa yang memuat seluruh 100 model LLM open-weight pada konteks 32K?
**Jawaban langsung:** Dalam **INT4 / Q4**, **4× H200 (564 GB)**, **8× A100 / H100 (640 GB)**, atau **4× B200 (768 GB)** memuat **seluruh 100 / 100 model** (termasuk Kimi K2 1T). Dalam **FP8 / INT8**, **8× H200 (1.128 GB)** atau **8× B200 (1.536 GB)** memuat **seluruh 100 / 100 model**. Tanpa GPU data center 80GB+, **8× L40S / RTX 4090 48GB (384 GB)** sudah memuat **99 / 100 model** dalam INT4.

### Berapa banyak model tambahan yang terbuka saat beralih dari 1× ke 4× RTX 4090 atau RTX 5090?
**Jawaban langsung:** Beralih dari `1×` ke **4× RTX 4090 (96 GB)** membuka **+29 model tambahan** pada 32K INT4 (**61 → 90 model**, mencakup seluruh kelas 70B dengan ruang KV yang lega). **4× RTX 5090 (128 GB)** juga mencapai **90 / 100 model**, sementara **8× RTX 5090 (256 GB)** mencapai **94 / 100 model**.

---

## 4. Sumber Daya CloudGPU Terkait

- **Kalkulator VRAM GPU Interaktif (6 bahasa termasuk Bahasa Indonesia):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Halaman Sewa GPU:** [RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Informasi Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus — lihat halaman harga):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time (sesuai halaman deploy):** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
