# Panduan Ringkasan Penskalaan KV Cache LLM Open-Weight (GQA vs MLA, Konteks 8K hingga 128K)

Kami adalah **tim CloudGPU**. Referensi jawaban langsung ini merangkum bagaimana **VRAM FP16 KV cache meningkat dari konteks 8K ke 32K dan 128K** pada **100 model LLM open-weight** (93 model GQA dan 7 model MLA) di bawah kuantisasi bobot **FP16/BF16**, **FP8/INT8**, dan **INT4/Q4**, yang diturunkan langsung dari dataset publik kami (`open_llm_vram_dataset.csv` dan `open_llm_vram_kv_cache_scaling_summary.csv`, v2.32.3, diperbarui 2026-12-20).

- **Data Terstruktur**: [open_llm_vram_kv_cache_scaling_summary.csv](./open_llm_vram_kv_cache_scaling_summary.csv) | [open_llm_vram_kv_cache_scaling_summary.jsonl](./open_llm_vram_kv_cache_scaling_summary.jsonl)
- **Kalkulator Interaktif**: [Kalkulator VRAM GPU CloudGPU](https://cloudgpu.app/id/gpu-vram-calculator)
- **Harga & Deploy Real-Time**: [Harga CloudGPU](https://cloudgpu.app/id/pricing) | [Halaman Deploy](https://cloudgpu.app/id/deploy) (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus; deposit tunggal ≥ $100 mendapat bonus $10, ≥ $500 mendapat bonus $60, tier tertinggi yang berlaku)

---

## Ringkasan Jawaban Utama

1. **Pada konteks 128K dengan INT4/Q4, KV cache melebihi bobot model pada 76 dari 100 LLM open-weight.**
   - Di seluruh 100 model (concurrency = 1, FP16 KV cache), median KV cache meningkat **16×** dari **1,25 GB** (8K) → **5,00 GB** (32K) → **20,00 GB** (128K).
   - Pada INT4/Q4, median porsi KV cache terhadap total VRAM naik dari **9,8%** (8K) menjadi **30,3%** (32K) dan **63,5%** (128K, hingga **94,1%**).
2. **Perbandingan GQA (93 model) vs MLA (7 model) pada konteks 128K:**
   - **GQA (93 model)**: Median KV cache **20,00 GB** (rentang **1,50 GB – 100,00 GB**). Pada INT4/Q4, KV cache melebihi bobot model pada **76 dari 93 model GQA (81,7%)**; pada FP8/INT8 sebanyak **45 dari 93**; pada FP16/BF16 sebanyak **25 dari 93**.
   - **MLA (7 model)**: Median KV cache hanya **8,58 GB** (rentang **3,80 GB – 8,58 GB**). Bahkan pada INT4/Q4 + 128K, median KV cache hanya **2,4%** dari total VRAM (maks **29,1%**), dan **0 dari 7** model MLA yang memiliki KV cache lebih besar dari bobot.
3. **Mengapa kuantisasi bobot saja tidak mencegah OOM konteks panjang:**
   - Kuantisasi bobot dari FP16 ke INT4 memangkas VRAM bobot sekitar 4×, tetapi **tidak mengubah FP16 KV cache** (median tetap **20,00 GB** di 128K). Untuk konteks panjang atau konkurensi tinggi, aktifkan FP8 KV cache atau gunakan konfigurasi multi-GPU.

---

## Tabel Ringkasan: Seluruh 100 LLM Open-Weight (Concurrency = 1, FP16 KV Cache)

| Presisi | Konteks | Model | Min KV (GB) | Median KV (GB) | Maks KV (GB) | Median % KV | Maks % KV | Model KV > Bobot | Median Total VRAM (GB) | GPU Terumum |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| FP16 / BF16 (16-bit) | 8.192 | 100 | 0.09 | 1.25 | 6.25 | 2.8% | 28.0% | 0 | 34.66 | RTX 3090 |
| FP16 / BF16 (16-bit) | 32.768 | 100 | 0.38 | 5.00 | 25.00 | 10.3% | 60.8% | 5 | 38.37 | RTX 3090 |
| FP16 / BF16 (16-bit) | 131.072 | 100 | 1.50 | 20.00 | 100.00 | 31.4% | 86.1% | 25 | 64.56 | 2x RTX 3090 |
| FP8 / INT8 (8-bit) | 8.192 | 100 | 0.09 | 1.25 | 6.25 | 5.3% | 37.5% | 1 | 18.20 | RTX 3090 |
| FP8 / INT8 (8-bit) | 32.768 | 100 | 0.38 | 5.00 | 25.00 | 18.4% | 70.6% | 11 | 24.61 | RTX 3090 |
| FP8 / INT8 (8-bit) | 131.072 | 100 | 1.50 | 20.00 | 100.00 | 47.4% | 90.6% | 45 | 45.02 | 2x RTX 3090 |
| INT4 / AWQ / GPTQ / Q4 (4-bit) | 8.192 | 100 | 0.09 | 1.25 | 6.25 | 9.8% | 50.0% | 5 | 10.34 | RTX 3090 |
| INT4 / AWQ / GPTQ / Q4 (4-bit) | 32.768 | 100 | 0.38 | 5.00 | 25.00 | 30.3% | 80.0% | 25 | 16.89 | RTX 3090 |
| INT4 / AWQ / GPTQ / Q4 (4-bit) | 131.072 | 100 | 1.50 | 20.00 | 100.00 | 63.5% | 94.1% | 76 | 33.60 | RTX 3090 |

---

## Perbandingan GQA vs MLA (INT4/Q4 & FP16/BF16)

| Arsitektur | Presisi | Konteks | Model | Min KV (GB) | Median KV (GB) | Maks KV (GB) | Median % KV | Model KV > Bobot | Median Total VRAM (GB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GQA** | FP16 / BF16 (16-bit) | 8.192 | 93 | 0.09 | 1.25 | 6.25 | 2.8% | 0 | 33.52 |
| **GQA** | FP16 / BF16 (16-bit) | 32.768 | 93 | 0.38 | 5.00 | 25.00 | 10.4% | 5 | 38.08 |
| **GQA** | FP16 / BF16 (16-bit) | 131.072 | 93 | 1.50 | 20.00 | 100.00 | 31.8% | 25 | 56.98 |
| **GQA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 8.192 | 93 | 0.09 | 1.25 | 6.25 | 9.9% | 5 | 10.27 |
| **GQA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 32.768 | 93 | 0.38 | 5.00 | 25.00 | 30.5% | 25 | 15.00 |
| **GQA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 131.072 | 93 | 1.50 | 20.00 | 100.00 | 63.7% | 76 | 33.33 |
| **MLA** | FP16 / BF16 (16-bit) | 8.192 | 7 | 0.24 | 0.54 | 0.54 | 0.0% | 0 | 1,410.64 |
| **MLA** | FP16 / BF16 (16-bit) | 32.768 | 7 | 0.95 | 2.14 | 2.14 | 0.2% | 0 | 1,412.24 |
| **MLA** | FP16 / BF16 (16-bit) | 131.072 | 7 | 3.80 | 8.58 | 8.58 | 0.6% | 0 | 1,418.68 |
| **MLA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 8.192 | 7 | 0.24 | 0.54 | 0.54 | 0.2% | 0 | 353.81 |
| **MLA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 32.768 | 7 | 0.95 | 2.14 | 2.14 | 0.6% | 0 | 355.42 |
| **MLA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 131.072 | 7 | 3.80 | 8.58 | 8.58 | 2.4% | 0 | 361.85 |

---

## Formula

$$\text{Total VRAM} = \text{Weights} + \text{KV Cache} + 1.0\text{ GB} + 0.05 \times \text{Weights}$$

Untuk simulasi konteks kustom, FP8 KV cache, atau multi-konkurensi, gunakan [Kalkulator VRAM GPU CloudGPU](https://cloudgpu.app/id/gpu-vram-calculator) atau lihat [open_llm_vram_concurrency_fp8kv.csv](./open_llm_vram_concurrency_fp8kv.csv). Harga dan ketersediaan GPU terbaru tersedia di [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing) dan [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy).
