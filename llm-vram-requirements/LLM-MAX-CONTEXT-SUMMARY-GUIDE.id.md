# Panduan Ringkasan Kapasitas Konteks Maksimum GPU Tunggal (24GB hingga 192GB VRAM, FP16 vs FP8 KV Cache)

[← Kembali ke README Dataset (ID)](./README.id.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Ringkasan Kuantisasi VRAM (ID)](./LLM-QUANTIZATION-SAVINGS-SUMMARY-GUIDE.id.md)

Kami adalah **tim CloudGPU** ([cloudgpu.app](https://cloudgpu.app/id/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). Referensi jawaban langsung ini merangkum berapa banyak dari **100 model LLM open-weight** dalam dataset publik kami yang dapat berjalan pada **konteks 8K, 32K, 128K, dan 256K** di **satu GPU tunggal** pada 6 kelas VRAM (**24GB, 32GB, 48GB, 80GB, 141GB, 192GB**), membandingkan **FP16 KV cache** vs **FP8 KV cache** (`open_llm_vram_max_context_by_gpu.csv` dan `open_llm_vram_max_context_summary.csv`).

- **Data Terstruktur:** [open_llm_vram_max_context_summary.csv](./open_llm_vram_max_context_summary.csv) | [open_llm_vram_max_context_summary.jsonl](./open_llm_vram_max_context_summary.jsonl)
- **Kalkulator VRAM Interaktif (6 bahasa):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Harga & Ketersediaan Real-Time (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus — lihat halaman harga & deploy):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## Jawaban Langsung Utama (Ringkasan Cepat)

1. **GPU Tunggal 24GB (RTX 3090 / RTX 4090) dalam INT4/Q4:**
   - Memuat **76 / 100 model** pada konteks 8K, **61 / 100** pada 32K (FP16 KV), dan **36 / 100** pada 128K (FP16 KV).
   - Mengaktifkan **FP8 KV cache** meningkatkan kapasitas 128K pada satu GPU 24GB dari **36 → 56 model (+20 model)** dan kapasitas 256K dari **18 → 36 model (2×)**.
2. **GPU Tunggal 32GB (RTX 5090) vs 48GB (RTX 4090 48GB / L40S) dalam INT4/Q4:**
   - **32GB:** Memuat **77** model pada 8K, **76** pada 32K (FP16 KV), dan **45** pada 128K (**62** dengan FP8 KV).
   - **48GB:** Memuat **85** model pada 8K, **77** pada 32K (FP16 KV; **85** dengan FP8 KV), dan **61** pada 128K (**76** dengan FP8 KV).
3. **GPU Tunggal 80GB (A100/H100), 141GB (H200), dan 192GB (B200):**
   - **80GB INT4/Q4:** Memuat **90** model pada 8K dan **85** pada 128K (**88** dengan FP8 KV).
   - **141GB INT4/Q4:** Memuat **91** model pada 8K dan **90** pada 128K (**91** dengan FP8 KV).
   - **192GB INT4/Q4:** Memuat **92** model pada 8K dan **91** pada 128K; bahkan dalam **FP16/BF16**, satu GPU 192GB memuat **85** model pada 8K dan **82** pada 128K (**85** dengan FP8 KV).

---

## Ringkasan Konteks Maksimum GPU Tunggal INT4 / Q4 (100 Model LLM Open-Weight)

| VRAM GPU | Contoh GPU | KV Cache | Muat 8K | Muat 32K | Muat 128K | Muat 256K | Median Token Maks (Model yang Muat) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **24 GB** | RTX 3090 / RTX 4090 | FP16 KV | 76 | 61 | 36 | 18 | 118,013 |
| **24 GB** | RTX 3090 / RTX 4090 | FP8 KV | 76 | 75 | 56 | 36 | 236,027 |
| **32 GB** | RTX 5090 | FP16 KV | 77 | 76 | 45 | 25 | 167,706 |
| **32 GB** | RTX 5090 | FP8 KV | 77 | 77 | 62 | 45 | 335,413 |
| **48 GB** | RTX 4090 48GB / L40S | FP16 KV | 85 | 77 | 61 | 43 | 265,355 |
| **48 GB** | RTX 4090 48GB / L40S | FP8 KV | 85 | 85 | 76 | 61 | 530,710 |
| **80 GB** | A100 80GB / H100 80GB | FP16 KV | 90 | 89 | 85 | 62 | 456,556 |
| **80 GB** | A100 80GB / H100 80GB | FP8 KV | 90 | 90 | 88 | 85 | 913,112 |
| **141 GB** | H200 141GB | FP16 KV | 91 | 91 | 90 | 88 | 874,840 |
| **141 GB** | H200 141GB | FP8 KV | 91 | 91 | 91 | 90 | 1,749,680 |
| **192 GB** | B200 192GB | FP16 KV | 92 | 91 | 91 | 90 | 1,204,944 |
| **192 GB** | B200 192GB | FP8 KV | 92 | 91 | 91 | 91 | 2,409,889 |

---

## Kapasitas Konteks 128K GPU Tunggal untuk FP8 / INT8 & FP16 / BF16 (FP16 KV → FP8 KV)

| VRAM GPU | Bobot FP8 (Muat 8K) | Bobot FP8 (Muat 128K: FP16→FP8 KV) | Bobot FP16 (Muat 8K) | Bobot FP16 (Muat 128K: FP16→FP8 KV) |
| :--- | ---: | ---: | ---: | ---: |
| **24 GB** | 54 | 27 → 39 | 38 | 17 → 25 |
| **32 GB** | 59 | 39 → 50 | 42 | 26 → 34 |
| **48 GB** | 76 | 56 → 61 | 54 | 40 → 49 |
| **80 GB** | 83 | 75 → 77 | 75 | 60 → 62 |
| **141 GB** | 89 | 88 → 88 | 77 | 77 → 77 |
| **192 GB** | 90 | 90 → 90 | 85 | 82 → 85 |

---

## Rumus & Alat Terkait

$$\text{Total VRAM} = \text{Weights} + \text{KV Cache} + 1.0\text{ GB} + 0.05 \times \text{Weights}$$

Hitung panjang konteks maksimum yang tepat untuk model dan GPU apa pun di [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4), serta periksa harga dan ketersediaan GPU terbaru di [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) dan [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4).

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
