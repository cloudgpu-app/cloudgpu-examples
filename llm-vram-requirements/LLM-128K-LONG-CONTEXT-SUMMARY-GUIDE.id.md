# Ringkasan VRAM LLM Open-Weight Konteks Panjang 128K (100 Model, 2026)

[← Kembali ke README Dataset (ID)](./README.id.md) | [Kalkulator VRAM GPU Interaktif (ID)](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Penskalaan KV Cache (GQA vs MLA)](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.id.md) | [English Version](./LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Berapa banyak VRAM GPU yang dibutuhkan LLM *open-weight* pada **konteks 128K (`131,072` token, concurrency=1, FP16 KV cache)**, dan berapa persen memori tersebut yang digunakan oleh KV cache? Dari **dataset 100 model open-weight** kami (`open_llm_vram_dataset.csv`), kami membuat tabel ringkasan turunan 15 baris untuk konteks 128K ([`open_llm_vram_128k_long_context_summary.csv`](./open_llm_vram_128k_long_context_summary.csv) / [`.jsonl`](./open_llm_vram_128k_long_context_summary.jsonl)) bagi **Seluruh 100 Model** dan 4 tingkat parameter (`<=8B`, `9B-35B`, `36B-100B`, `>100B`) × **FP16, FP8, dan INT4** (`Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. VRAM Konteks Panjang 128K & Porsi KV Cache (INT4 / Q4, Concurrency = 1)

| Tingkat Parameter | Model | Median Total VRAM (GB) | Median KV Cache (GB) | Median Porsi KV (%) | Cocok 24 GB | Cocok 48 GB | Cocok 80 GB | Cocok 141 GB (H200) | Cocok 192 GB (B200) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Seluruh 100 Model** | 100 | **33.60** | 20.00 | **63.5%** | **36** | **61** | **85** | **90** | **91** |
| **≤ 8B** | 28 | **15.34** | 13.50 | **75.7%** | **25** | **26** | **28** | **28** | **28** |
| **9B – 35B** | 47 | **33.60** | 24.00 | **64.1%** | **11** | **33** | **46** | **47** | **47** |
| **36B – 100B** | 10 | **78.06** | 40.00 | **50.9%** | 0 | **2** | **9** | **10** | **10** |
| **> 100B** | 15 | **235.00** | 23.50 | **12.6%** | 0 | 0 | **2** | **5** | **6** |

---

## 2. Perbandingan Presisi untuk Seluruh 100 Model pada Konteks 128K

| Presisi | Min VRAM (GB) | Median VRAM (GB) | Maks VRAM (GB) | Median Porsi KV (%) | Cocok 24 GB | Cocok 48 GB | Cocok 80 GB | Cocok 141 GB | Cocok 192 GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **FP16 / BF16 (16-bit)** | 3.53 | **64.56** | 2109.58 | 31.4% | 17 | 40 | 60 | 77 | 82 |
| **FP8 / INT8 (8-bit)** | 3.01 | **45.02** | 1059.58 | 47.4% | 27 | 56 | 75 | 88 | 90 |
| **INT4 / AWQ / GPTQ / Q4** | 2.76 | **33.60** | 534.58 | 63.5% | **36** | **61** | **85** | **90** | **91** |

---

## 3. Jawaban Langsung Pertanyaan VRAM Konteks Panjang 128K

### Mengapa KV cache mendominasi VRAM pada konteks 128K?
**Jawaban langsung:** Pada konteks 128K dengan FP16 KV cache, KV cache saja menyumbang median **63.5%** dari total VRAM di seluruh 100 model INT4 (**75.7%** untuk model `≤8B`, **64.1%** untuk `9B–35B`, dan **50.9%** untuk `36B–100B`). Kuantisasi bobot dari FP16 ke INT4 memangkas memori bobot hingga 4×, tetapi tidak mengubah FP16 KV cache—sehingga mengaktifkan **FP8 KV cache** sering kali diperlukan agar beban kerja 128K muat di GPU berkapasitas lebih kecil.

### GPU tunggal mana yang memuat mayoritas dari 100 LLM open-weight pada konteks 128K?
**Jawaban langsung:** Pada INT4 di konteks 128K (concurrency=1), satu **GPU 48 GB** ([L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/id/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) memuat **61 / 100 model**, satu **GPU 80 GB** ([A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) memuat **85 / 100 model** (termasuk `9 / 10` model kelas `36B–100B`), dan satu **141 GB [H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** memuat **90 / 100 model** (`100%` dari semua model `≤100B`).

---

## 4. Sumber Daya CloudGPU Terkait

- **Kalkulator VRAM GPU Interaktif (6 bahasa termasuk Bahasa Indonesia):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Informasi Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus — lihat halaman harga):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time (sesuai halaman deploy):** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
