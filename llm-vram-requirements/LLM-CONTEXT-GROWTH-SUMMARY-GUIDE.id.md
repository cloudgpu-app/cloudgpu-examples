# Ringkasan Pertumbuhan VRAM LLM Open-Weight Berdasarkan Panjang Konteks: 8K vs 32K vs 128K (100 Model, 2026)

[← Kembali ke README Dataset (ID)](./README.id.md) | [Kalkulator VRAM GPU Interaktif (ID)](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Penskalaan KV Cache (GQA vs MLA)](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.id.md) | [English Version](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Berapa tambahan VRAM GPU yang dibutuhkan saat memperpanjang konteks LLM *open-weight* dari **8K (`8,192`) → 32K (`32,768`) → 128K (`131,072`)** token, dan berapa banyak model yang tidak lagi muat di satu GPU 24 GB, 48 GB, atau 80 GB? Dari **dataset 100 model open-weight** kami (`open_llm_vram_dataset.csv`), kami membuat tabel ringkasan turunan 15 baris ([`open_llm_vram_context_growth_summary.csv`](./open_llm_vram_context_growth_summary.csv) / [`.jsonl`](./open_llm_vram_context_growth_summary.jsonl)) untuk **Seluruh 100 Model** dan 4 tingkat ukuran parameter (`<=8B`, `9B-35B`, `36B-100B`, `>100B`) × **FP16, FP8, dan INT4** (`concurrency=1`, FP16 KV cache, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. Pertumbuhan VRAM 8K → 32K → 128K (INT4 / Q4, Concurrency = 1)

| Tingkat Parameter | Model | Median 8K (GB) | Median 32K (GB) | Median 128K (GB) | Median +Δ 8K→32K | Median +Δ 8K→128K | Cocok 24 GB (8K→32K→128K) | Cocok 48 GB (8K→32K→128K) | Cocok 80 GB (8K→32K→128K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Seluruh 100 Model** | 100 | **10.34** | **16.89** | **33.60** | +3.75 GB (+29.4%) | +18.75 GB (+147.0%) | **76 → 61 → 36** | **85 → 77 → 61** | **90 → 89 → 85** |
| **≤ 8B** | 28 | **4.12** | **6.72** | **15.34** | +2.53 GB (+48.8%) | +12.66 GB (+243.8%) | **28 → 28 → 25** | **28 → 28 → 26** | **28 → 28 → 28** |
| **9B – 35B** | 47 | **12.40** | **17.45** | **33.60** | +4.50 GB (+30.1%) | +22.50 GB (+150.7%) | **47 → 33 → 11** | **47 → 47 → 33** | **47 → 47 → 46** |
| **36B – 100B** | 10 | **40.56** | **48.06** | **78.06** | +7.50 GB (+18.2%) | +37.50 GB (+91.2%) | **1 → 0 → 0** | **10 → 2 → 2** | **10 → 10 → 9** |
| **> 100B** | 15 | **212.50** | **217.00** | **235.00** | +4.41 GB (+2.7%) | +22.04 GB (+13.4%) | 0 → 0 → 0 | 0 → 0 → 0 | **5 → 4 → 2** |

---

## 2. Perbandingan Presisi untuk Seluruh 100 Model (8K → 32K → 128K)

| Presisi | Median 8K (GB) | Median 32K (GB) | Median 128K (GB) | Median Kenaikan 8K→32K | Median Kenaikan 8K→128K | Cocok 24 GB (8K→128K) | Cocok 48 GB (8K→128K) | Cocok 80 GB (8K→128K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **FP16 / BF16 (16-bit)** | 34.66 | 38.37 | 64.56 | +3.75 GB (+8.3%) | +18.75 GB (+41.7%) | 38 → 17 | 54 → 40 | 75 → 60 |
| **FP8 / INT8 (8-bit)** | 18.20 | 24.61 | 45.02 | +3.75 GB (+16.0%) | +18.75 GB (+80.1%) | 54 → 27 | 76 → 56 | 83 → 75 |
| **INT4 / AWQ / GPTQ / Q4** | 10.34 | 16.89 | 33.60 | +3.75 GB (+29.4%) | +18.75 GB (+147.0%) | **76 → 36** | **85 → 61** | **90 → 85** |

---

## 3. Jawaban Langsung Pertanyaan Penskalaan Konteks

### Berapa tambahan VRAM saat beralih dari konteks 8K ke 32K atau 128K?
**Jawaban langsung:** Di seluruh 100 model *open-weight* dengan FP16 KV cache (concurrency=1), memperpanjang konteks dari **8K ke 32K** menambah median **+3.75 GB** (`+29.4%` di INT4, `+16.0%` di FP8, `+8.3%` di FP16), sedangkan dari **8K ke 128K** menambah median **+18.75 GB** (`+147.0%` di INT4, `+80.1%` di FP8, `+41.7%` di FP16). Karena KV cache tumbuh linear terhadap panjang konteks terlepas dari kuantisasi bobot, model INT4 berukuran kecil mengalami lonjakan relatif terbesar (median `+243.8%` untuk model `≤8B` di 128K).

### Seberapa besar konteks 128K mengurangi kompatibilitas GPU tunggal?
**Jawaban langsung:** Pada INT4 (concurrency=1), **GPU tunggal 24 GB** ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/id/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) turun dari **76 / 100** model di 8K menjadi **61** di 32K dan **36** di 128K—kehilangan **40 model** (terutama di kelas `9B–35B` yang turun dari `47 → 11`). **GPU tunggal 48 GB** ([L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/id/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) turun dari **85 → 61**, sementara **GPU tunggal 80 GB** ([A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) tetap menampung **85 / 100** model pada konteks 128K.

---

## 4. Sumber Daya CloudGPU Terkait

- **Kalkulator VRAM GPU Interaktif (6 bahasa termasuk Bahasa Indonesia):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Informasi Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus — lihat halaman harga):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time (sesuai halaman deploy):** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
