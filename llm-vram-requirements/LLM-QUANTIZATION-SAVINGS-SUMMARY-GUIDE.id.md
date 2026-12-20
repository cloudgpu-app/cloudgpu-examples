# Ringkasan Penghematan VRAM Kuantisasi LLM Open-Weight (FP16 → FP8 & INT4 pada 100 Model, 2026)

[← Kembali ke README Dataset (ID)](./README.id.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Panduan Kuantisasi VRAM (ID)](./QUANTIZATION-VRAM-GUIDE.id.md) | [Konteks Maks per GPU (ID)](./MAX-CONTEXT-BY-GPU.id.md)

Kami adalah **tim CloudGPU** ([cloudgpu.app](https://cloudgpu.app/id/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). Berapa banyak total VRAM GPU yang benar-benar dihemat oleh kuantisasi bobot (*weight quantization*) setelah **KV cache** dan **runtime overhead** ikut dihitung? Dari **dataset 100 model LLM open-weight** kami (`open_llm_vram_dataset.csv`), kami menyusun tabel ringkasan turunan 30 baris ([`open_llm_vram_quantization_savings_summary.csv`](./open_llm_vram_quantization_savings_summary.csv) / [`.jsonl`](./open_llm_vram_quantization_savings_summary.jsonl)) yang mengukur penurunan total VRAM **FP16 → FP8 (8-bit)** dan **FP16 → INT4 (4-bit)** pada panjang konteks **8K, 32K, dan 128K** (`Total VRAM = Bobot + KV Cache + 1,0 GB + 5% × Bobot`, concurrency=1, FP16 KV cache).

---

## 1. Penghematan VRAM Kuantisasi Keseluruhan 100 Model (Konteks 8K / 32K / 128K)

| Konteks | Transisi Kuantisasi | Median VRAM FP16 (GB) | Median VRAM Target (GB) | Median Hemat (GB) | Rata-rata Hemat VRAM (%) | Muat di 24 GB (FP16 → Target) | Muat di 48 GB (FP16 → Target) | Muat di 80 GB (FP16 → Target) |
|---|---|---:|---:|---:|---:|---|---|---|
| **8K** | **FP16 → FP8** | 34.66 | 18.20 | 16.49 | **45.16%** | 38 → **54** | 54 → **76** | 75 → **83** |
| **8K** | **FP16 → INT4** | 34.66 | 10.34 | 24.73 | **67.73%** | 38 → **76** | 54 → **85** | 75 → **90** |
| **32K** | **FP16 → FP8** | 38.37 | 24.61 | 16.49 | **40.81%** | 35 → **49** | 52 → **75** | 73 → **77** |
| **32K** | **FP16 → INT4** | 38.37 | 16.89 | 24.73 | **61.22%** | 35 → **61** | 52 → **77** | 73 → **89** |
| **128K** | **FP16 → FP8** | 64.56 | 45.02 | 16.49 | **31.53%** | 17 → **27** | 40 → **56** | 60 → **75** |
| **128K** | **FP16 → INT4** | 64.56 | 33.60 | 24.73 | **47.29%** | 17 → **36** | 40 → **61** | 60 → **85** |

---

## 2. Penghematan Kuantisasi Berdasarkan Kelas Parameter (Konteks 32K)

| Kelas Parameter | Jumlah Model | Transisi | Median FP16 (GB) | Median Target (GB) | Median Hemat (GB) | Rata-rata Hemat (%) | Muat 24 GB | Muat 48 GB | Muat 80 GB |
|---|---:|---|---:|---:|---:|---:|---|---|---|
| **Kecil (1B–10B)** | 37 | FP16 → FP8 | 18.71 | 10.73 | 7.67 | 33.71% | 35 → 36 | 37 → 37 | 37 → 37 |
| **Kecil (1B–10B)** | 37 | FP16 → INT4 | 18.71 | 7.02 | 11.50 | 50.57% | 35 → **37** | 37 → 37 | 37 → 37 |
| **Menengah (11B–35B)** | 38 | FP16 → FP8 | 56.40 | 31.20 | 25.20 | 42.81% | 0 → 13 | 15 → **38** | 36 → 38 |
| **Menengah (11B–35B)** | 38 | FP16 → INT4 | 56.40 | 19.01 | 37.80 | 64.22% | 0 → **24** | 15 → **38** | 36 → 38 |
| **Besar (36B–80B)** | 10 | FP16 → FP8 | 159.26 | 85.13 | 74.13 | 46.78% | 0 → 0 | 0 → 0 | 0 → 2 |
| **Besar (36B–80B)** | 10 | FP16 → INT4 | 159.26 | 48.06 | 111.20 | 70.17% | 0 → 0 | 0 → 2 | 0 → **10** |
| **Frontier (81B+)** | 15 | FP16 → FP8 | 847.00 | 427.00 | 420.00 | 49.27% | 0 → 0 | 0 → 0 | 0 → 0 |
| **Frontier (81B+)** | 15 | FP16 → INT4 | 847.00 | 217.00 | 630.00 | 73.90% | 0 → 0 | 0 → 0 | 0 → 4 |

---

## 3. Jawaban Langsung untuk Pertanyaan Umum Kuantisasi

### Apakah kuantisasi INT4 benar-benar memangkas total VRAM LLM sebesar 75%?
**Jawaban langsung:** Hanya untuk bobot model (*weights*), bukan total VRAM. Di seluruh 100 model dalam dataset kami, **FP16 → INT4** mengurangi total VRAM rata-rata sebesar **67,73%** pada konteks 8K, **61,22%** pada konteks 32K, dan **47,29%** pada konteks 128K—karena FP16 KV cache dan runtime overhead tetap sebesar 1 GB tidak ikut menyusut ketika hanya bobot yang dikuantisasi.

### Ukuran model mana yang paling diuntungkan oleh FP8 atau INT4 pada GPU tunggal?
**Jawaban langsung:** **Model kelas menengah 11B–35B** (38 model). Pada konteks 32K, **0 dari 38 model** muat di GPU 24 GB pada presisi FP16, sedangkan **13 model** muat di FP8 dan **24 model** muat di INT4; pada GPU 48 GB ([L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/id/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)), **seluruh 38 model** dapat berjalan di satu GPU setelah dikuantisasi ke FP8 atau INT4. Demikian pula, **seluruh 10 model** di kelas **36B–80B** muat pada satu **GPU 80 GB** ([A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) pada konteks 32K dalam format INT4 (dibandingkan **0 dari 10** dalam FP16).

---

## 4. Sumber Daya CloudGPU Terkait

- **Kalkulator VRAM GPU Interaktif (6 bahasa termasuk Bahasa Indonesia):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Halaman Sewa GPU:** [RTX 4090 (24 GB)](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S (48 GB)](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 80GB](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Informasi Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus — lihat halaman harga):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time (sesuai halaman deploy):** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
