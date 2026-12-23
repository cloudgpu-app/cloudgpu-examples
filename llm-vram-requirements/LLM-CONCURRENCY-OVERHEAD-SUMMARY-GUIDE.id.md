# Ringkasan Overhead Konkurensi LLM: Lonjakan VRAM 1 → 4 Pengguna Konkuren (100 Model Open-Weight, 2026)

[← Kembali ke README Dataset (ID)](./README.id.md) | [Kalkulator VRAM GPU Interaktif (ID)](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Ringkasan Penghematan FP8 KV (c=4)](./LLM-FP8-KV-SAVINGS-SUMMARY-GUIDE.id.md) | [English Version](./LLM-CONCURRENCY-OVERHEAD-SUMMARY-GUIDE.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Berapa tambahan VRAM GPU yang dibutuhkan saat menskalakan LLM *open-weight* dari **1 pengguna menjadi 4 pengguna konkuren**? Menggunakan **dataset 100 model open-weight** kami (`open_llm_vram_dataset.csv` dan `open_llm_vram_concurrency_fp8kv.csv`), kami menghasilkan tabel ringkasan turunan 20 baris ([`open_llm_vram_concurrency_overhead_summary.csv`](./open_llm_vram_concurrency_overhead_summary.csv) / [`.jsonl`](./open_llm_vram_concurrency_overhead_summary.jsonl)) yang mengukur **lonjakan VRAM konkurensi 1 → 4** pada bobot INT4 untuk konteks **32K dan 128K** dengan **FP16 vs FP8 KV cache** (`Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. Ringkasan Lonjakan VRAM Konkurensi 1 → 4 untuk 100 Model (Bobot INT4)

| Panjang Konteks | Presisi KV Cache | Median VRAM c=1 (GB) | Median VRAM c=4 (GB) | Median Tambahan VRAM (GB) | Rata-rata Kenaikan (%) | Cocok 24 GB (c=1 → c=4) | Cocok 48 GB (c=1 → c=4) | Cocok 80 GB (c=1 → c=4) |
|---|---|---:|---:|---:|---:|---|---|---|
| **32K** | **FP16 KV** | 16.89 | 33.60 | **+15.00** | **+93.72%** | 61 → **36** | 77 → **61** | 89 → **85** |
| **32K** | **FP8 KV** | 16.89 | 23.01 | **+5.00** | **+31.24%** | 61 → **56** | 77 → **76** | 89 → **88** |
| **128K** | **FP16 KV** | 33.60 | 95.75 | **+60.00** | **+174.06%** | 36 → **7** | 61 → **19** | 85 → **39** |
| **128K** | **FP8 KV** | 33.60 | 55.86 | **+20.00** | **+58.02%** | 36 → **18** | 61 → **43** | 85 → **62** |

---

## 2. Jawaban Langsung Pertanyaan Penskalaan Konkurensi

### Berapa tambahan VRAM yang dibutuhkan 4 pengguna konkuren pada konteks 128K?
**Jawaban langsung:** Di seluruh 100 model pada bobot INT4 dengan **FP16 KV cache**, menskalakan sesi 128K dari 1 ke 4 pengguna konkuren menambah median **+60.00 GB** (kenaikan rata-rata **+174.06%** pada total VRAM), menurunkan kompatibilitas **GPU tunggal 80 GB** ([A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) dari **85 model menjadi 39 model**.

### Seberapa besar FP8 KV cache mengurangi overhead konkurensi?
**Jawaban langsung:** Beralih ke **FP8 KV cache** (`--kv-cache-dtype fp8` di vLLM / SGLang) memangkas median penalti konkurensi 1→4 pada 32K dari **+15.00 GB** menjadi **+5.00 GB** (mempertahankan **56 dari 61 model** pada **GPU tunggal 24 GB** seperti [RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)), dan pada 128K dari **+60.00 GB** menjadi **+20.00 GB** (memulihkan kompatibilitas **48 GB [L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)** tunggal dari **19 menjadi 43 model** serta **80 GB** tunggal dari **39 menjadi 62 model**).

---

## 3. Sumber Daya CloudGPU Terkait

- **Kalkulator VRAM GPU Interaktif (6 bahasa termasuk Bahasa Indonesia):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Sewa GPU untuk Inferensi LLM & vLLM:** [Inferensi LLM](https://cloudgpu.app/id/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [Hosting vLLM](https://cloudgpu.app/id/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Informasi Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus — lihat halaman harga):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time (sesuai halaman deploy):** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
