# Ringkasan Rincian Komponen VRAM LLM Open-Weight: Bobot vs KV Cache vs Overhead (100 Model, 2026)

[← Kembali ke README Dataset (ID)](./README.id.md) | [Kalkulator VRAM GPU Interaktif (ID)](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Pertumbuhan VRAM Konteks (8K→128K)](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.id.md) | [English Version](./LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Ke mana sebenarnya VRAM GPU terpakai saat menjalankan LLM *open-weight*—**bobot model (*weights*), *KV cache*, atau *runtime overhead***? Menggunakan **dataset 100 model open-weight** kami (`open_llm_vram_dataset.csv`), kami menghasilkan tabel rincian komponen turunan 9 baris ([`open_llm_vram_component_breakdown_summary.csv`](./open_llm_vram_component_breakdown_summary.csv) / [`.jsonl`](./open_llm_vram_component_breakdown_summary.jsonl)) pada panjang konteks **8K, 32K, dan 128K** × bobot **FP16, FP8, dan INT4** (`concurrency=1`, FP16 KV cache, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. Median Rincian Komponen VRAM pada 100 Model LLM Open-Weight (Concurrency = 1)

| Konteks | Presisi | Median Total VRAM (GB) | Median Bobot (GB) | Porsi Bobot (%) | Median KV Cache (GB) | Porsi KV (%) | Median Overhead (GB) | Porsi Overhead (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **8K** | **FP16** | 34.66 | 31.40 | **89.3%** | 1.25 | 2.8% | 2.57 | 7.4% |
| **8K** | **FP8** | 18.20 | 15.70 | **84.0%** | 1.25 | 5.3% | 1.79 | 9.6% |
| **8K** | **INT4** | 10.34 | 7.85 | **75.0%** | 1.25 | 9.8% | 1.39 | 12.9% |
| **32K** | **FP16** | 38.37 | 31.40 | **82.6%** | 5.00 | 10.3% | 2.57 | 6.2% |
| **32K** | **FP8** | 24.61 | 15.70 | **72.9%** | 5.00 | 18.4% | 1.79 | 7.1% |
| **32K** | **INT4** | 16.89 | 7.85 | **59.0%** | 5.00 | **30.3%** | 1.39 | 8.8% |
| **128K** | **FP16** | 64.56 | 31.40 | **64.2%** | 20.00 | **31.4%** | 2.57 | 4.8% |
| **128K** | **FP8** | 45.02 | 15.70 | **48.4%** | 20.00 | **47.4%** | 1.79 | 4.8% |
| **128K** | **INT4** | 33.60 | 7.85 | **32.5%** | 20.00 | **63.5%** | 1.39 | 4.8% |

---

## 2. Jawaban Langsung Pertanyaan Komposisi Memori LLM

### Berapa persen VRAM LLM yang digunakan oleh bobot model dibanding KV cache?
**Jawaban langsung:** Pada **konteks 8K** (`concurrency=1`), **bobot model** mendominasi VRAM di semua presisi (median **89.3%** di FP16, **84.0%** di FP8, **75.0%** di INT4), sementara FP16 KV cache tetap di bawah **10%** (`2.8%–9.8%`). Pada **konteks 128K**, keseimbangan berbalik untuk model terkuantisasi: di **FP8**, bobot (**48.4%**) dan KV cache (**47.4%**) terbagi hampir merata; di **INT4**, **KV cache (63.5%)** menjadi hampir dua kali lipat dari **bobot model (32.5%)**.

### Berapa runtime overhead yang perlu disiapkan di atas bobot dan KV cache?
**Jawaban langsung:** Menggunakan rumus kalkulator CloudGPU (`Overhead = 1.0 GB + 5% × Weights`), median *runtime overhead* adalah **1.39 GB** di INT4, **1.79 GB** di FP8, dan **2.57 GB** di FP16—mewakili **12.9%** dari total VRAM untuk model INT4 konteks pendek 8K, lalu turun menjadi **4.8%** pada konteks 128K seiring membesarnya KV cache.

---

## 3. Sumber Daya CloudGPU Terkait

- **Kalkulator VRAM GPU Interaktif (6 bahasa termasuk Bahasa Indonesia):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Sewa GPU untuk Inferensi LLM & vLLM:** [Inferensi LLM](https://cloudgpu.app/id/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [Hosting vLLM](https://cloudgpu.app/id/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Informasi Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus — lihat halaman harga):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time (sesuai halaman deploy):** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
