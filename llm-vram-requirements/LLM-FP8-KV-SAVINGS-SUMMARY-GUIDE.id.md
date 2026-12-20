# Panduan Ringkasan Penghematan FP8 KV Cache LLM Open-Weight (Concurrency = 4, Konteks 32K & 128K)

Kami adalah **tim CloudGPU**. Referensi jawaban langsung ini mengukur berapa banyak total VRAM GPU yang dihemat—dan seberapa sering Anda dapat turun ke tier GPU yang lebih kecil—saat beralih dari **FP16 KV cache ke FP8 KV cache** pada **concurrency = 4** di **100 model LLM open-weight** (93 model GQA dan 7 model MLA), berdasarkan dataset publik kami (`open_llm_vram_concurrency_fp8kv.csv` dan `open_llm_vram_fp8_kv_savings_summary.csv`, v2.33.3, diperbarui 2026-12-20).

- **Data Terstruktur**: [open_llm_vram_fp8_kv_savings_summary.csv](./open_llm_vram_fp8_kv_savings_summary.csv) | [open_llm_vram_fp8_kv_savings_summary.jsonl](./open_llm_vram_fp8_kv_savings_summary.jsonl)
- **Kalkulator Interaktif**: [Kalkulator VRAM GPU CloudGPU](https://cloudgpu.app/id/gpu-vram-calculator)
- **Harga & Deploy Real-Time**: [Harga CloudGPU](https://cloudgpu.app/id/pricing) | [Halaman Deploy](https://cloudgpu.app/id/deploy) (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus; deposit tunggal ≥ $100 mendapat bonus $10, ≥ $500 mendapat bonus $60, tier tertinggi yang berlaku)

---

## Ringkasan Jawaban Utama

1. **Pada konteks 128K (concurrency = 4, INT4/Q4), FP8 KV cache menurunkan tier GPU untuk 78 dari 100 model (78,0%).**
   - Median total VRAM turun dari **95,75 GB** menjadi **55,86 GB**, menghemat median **40,00 GB** (**43,7%**, hingga **200,00 GB / 49,2%**).
2. **Pada konteks 32K (concurrency = 4, INT4/Q4), FP8 KV cache menurunkan tier GPU untuk 39 dari 100 model (39,0%).**
   - Median total VRAM turun dari **33,60 GB** menjadi **23,01 GB** (masuk di bawah batas GPU tunggal 24 GB), menghemat median **10,00 GB** (**31,7%**, hingga **50,00 GB / 47,1%**).
3. **Perbandingan GQA (93 model) vs MLA (7 model) dengan FP8 KV cache:**
   - **GQA (93 model)**: Pada 128K + INT4/Q4, menghemat median **40,00 GB (43,8%)** dan menurunkan tier GPU untuk **72 dari 93 model (77,4%)**.
   - **MLA (7 model)**: Pada 32K menghemat **4,29 GB** (0 penurunan tier). Pada 128K + INT4/Q4 menghemat **17,16 GB (4,4%)**, cukup untuk menurunkan tier **6 dari 7 model (85,7%)** melewati batas klaster.

---

## Tabel Ringkasan: Seluruh 100 LLM Open-Weight (Concurrency = 4)

| Presisi | Konteks | Model | Median FP16 KV (GB) | Median FP8 KV (GB) | Median Hemat (GB) | Maks Hemat (GB) | Median Hemat % | Maks Hemat % | Penurunan Tier GPU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 / BF16 (16-bit) | 32.768 | 100 | 64.56 | 48.22 | 10.00 | 50.00 | 15.7% | 43.1% | 33 / 100 (33.0%) |
| FP16 / BF16 (16-bit) | 131.072 | 100 | 131.40 | 89.05 | 40.00 | 200.00 | 32.3% | 48.1% | 59 / 100 (59.0%) |
| FP8 / INT8 (8-bit) | 32.768 | 100 | 45.02 | 32.77 | 10.00 | 50.00 | 23.7% | 45.3% | 23 / 100 (23.0%) |
| FP8 / INT8 (8-bit) | 131.072 | 100 | 110.72 | 66.20 | 40.00 | 200.00 | 39.2% | 48.7% | 64 / 100 (64.0%) |
| INT4 / AWQ / GPTQ / Q4 (4-bit) | 32.768 | 100 | 33.60 | 23.01 | 10.00 | 50.00 | 31.7% | 47.1% | 39 / 100 (39.0%) |
| INT4 / AWQ / GPTQ / Q4 (4-bit) | 131.072 | 100 | 95.75 | 55.86 | 40.00 | 200.00 | 43.7% | 49.2% | 78 / 100 (78.0%) |

---

## Perbandingan GQA vs MLA (Concurrency = 4)

| Arsitektur | Presisi | Konteks | Model | Median FP16 KV (GB) | Median FP8 KV (GB) | Median Hemat (GB) | Median Hemat % | Penurunan Tier GPU |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GQA** | FP16 / BF16 (16-bit) | 32.768 | 93 | 56.98 | 44.37 | 10.00 | 15.9% | 33 / 93 (35.5%) |
| **GQA** | FP16 / BF16 (16-bit) | 131.072 | 93 | 130.32 | 83.45 | 40.00 | 32.6% | 57 / 93 (61.3%) |
| **GQA** | FP8 / INT8 (8-bit) | 32.768 | 93 | 42.23 | 28.99 | 10.00 | 23.9% | 23 / 93 (24.7%) |
| **GQA** | FP8 / INT8 (8-bit) | 131.072 | 93 | 106.20 | 65.66 | 40.00 | 39.3% | 64 / 93 (68.8%) |
| **GQA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 32.768 | 93 | 33.33 | 21.61 | 10.00 | 31.9% | 39 / 93 (41.9%) |
| **GQA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 131.072 | 93 | 93.60 | 53.60 | 40.00 | 43.8% | 72 / 93 (77.4%) |
| **MLA** | FP16 / BF16 (16-bit) | 32.768 | 7 | 1,418.68 | 1,414.39 | 4.29 | 0.3% | 0 / 7 (0.0%) |
| **MLA** | FP16 / BF16 (16-bit) | 131.072 | 7 | 1,444.41 | 1,427.26 | 17.15 | 1.2% | 2 / 7 (28.6%) |
| **MLA** | FP8 / INT8 (8-bit) | 32.768 | 7 | 714.13 | 709.84 | 4.29 | 0.6% | 0 / 7 (0.0%) |
| **MLA** | FP8 / INT8 (8-bit) | 131.072 | 7 | 739.86 | 722.71 | 17.15 | 2.3% | 0 / 7 (0.0%) |
| **MLA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 32.768 | 7 | 361.85 | 357.56 | 4.29 | 1.2% | 0 / 7 (0.0%) |
| **MLA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 131.072 | 7 | 387.59 | 370.43 | 17.16 | 4.4% | 6 / 7 (85.7%) |

---

## Formula & Alat

$$\text{Total VRAM} = \text{Weights} + \text{KV Cache} + 1.0\text{ GB} + 0.05 \times \text{Weights}$$

Simulasikan konkurensi dan FP8 KV cache secara interaktif di [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator), dan lihat harga serta ketersediaan GPU terbaru di [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing) dan [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy).
