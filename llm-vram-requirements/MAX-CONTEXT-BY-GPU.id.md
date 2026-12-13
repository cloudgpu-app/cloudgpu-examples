# Panjang Konteks Maksimum & Konkurensi per Tier GPU (v2.2.2)

[Kembali ke README (ID)](./README.id.md) | [English](./MAX-CONTEXT-BY-GPU.md) | [简体中文](./MAX-CONTEXT-BY-GPU.zh-CN.md) | [日本語](./MAX-CONTEXT-BY-GPU.ja.md) | [Multi-GPU (ID)](./MULTI-GPU-GUIDE.id.md) | [KV Cache / FP8 KV (ID)](./KV-CACHE-VRAM-GUIDE.id.md)

Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`). Seluruh angka di bawah ini diambil langsung dari [`open_llm_vram_max_context_by_gpu.csv`](./open_llm_vram_max_context_by_gpu.csv) (tersedia juga dalam `.jsonl` dan `.parquet`), dihitung dengan rumus terbuka yang sama seperti [Kalkulator VRAM GPU CloudGPU](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`../hf-vram-calculator-space/vram_calc.py`):

- **Base VRAM** = `weights_gb + overhead_gb`, dengan `weights_gb = params_b × bits / 8` dan `overhead_gb = 1.0 + 0.05 × weights_gb`.
- **Sisa Anggaran KV** = `gpu_vram_gb − base_vram_gb`.
- **Total Token KV Maksimum** (panjang konteks × jumlah permintaan konkuren) = `floor((remaining_gb × 1024³) / kv_bytes_per_token)`.

---

## Token Konteks Maksimum pada GPU Tunggal (FP16 KV Cache vs FP8 KV Cache)

> Nilai menunjukkan **total anggaran token KV cache** (konteks × konkurensi) yang muat pada satu GPU setelah bobot model dan overhead runtime. `0` berarti bobot model + overhead saja sudah melebihi VRAM GPU tersebut.

| Model | Presisi | Base VRAM (GB) | 24 GB (RTX 4090) FP16 KV | 32 GB (RTX 5090) FP16 KV | 48 GB (L40S) FP16 KV / FP8 KV | 80 GB (H100 / A100) FP16 KV / FP8 KV | 141 GB (H200) FP16 KV | 192 GB (B200) FP16 KV | Halaman VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Llama 3.3 70B Instruct | INT4 (4-bit) | 38.06 | 0 | 0 | 32,571 / 65,142 | 137,428 / 274,857 | 337,313 | 504,430 | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Llama 3.3 70B Instruct | FP8/INT8 (8-bit) | 75.13 | 0 | 0 | 0 / 0 | 15,958 / 31,916 | 215,842 | 382,959 | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Qwen3-32B | INT4 (4-bit) | 18.22 | 23,674 | 56,442 | 121,978 / 243,957 | 253,050 / 506,101 | 502,906 | 711,802 | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Qwen3-32B | FP8/INT8 (8-bit) | 35.44 | 0 | 0 | 51,445 / 102,891 | 182,517 / 365,035 | 432,373 | 641,269 | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Qwen3-32B | FP16/BF16 (16-bit) | 69.88 | 0 | 0 | 0 / 0 | 41,451 / 82,903 | 291,307 | 500,203 | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Gemma 3 27B IT | INT4 (4-bit) | 15.39 | 18,202 | 35,114 | 68,939 / 137,879 | 136,589 / 273,179 | 265,547 | 373,364 | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Mistral Small 3.1 24B | INT4 (4-bit) | 13.60 | 68,157 | 120,586 | 225,443 / 450,887 | 435,159 / 870,318 | 834,928 | 1,169,162 | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Llama 3.1 8B Instruct | FP16/BF16 (16-bit) | 17.86 | 50,298 | 115,834 | 246,906 / 493,813 | 509,050 / 1,018,101 | 1,008,762 | 1,426,554 | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| gpt-oss-120b (MoE) | INT4 (4-bit) | 62.32 | 0 | 0 | 0 / 0 | 257,483 / 514,967 | 1,145,860 | 1,888,601 | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| gpt-oss-120b (MoE) | FP8/INT8 (8-bit) | 123.64 | 0 | 0 | 0 / 0 | 0 / 0 | 252,823 | 995,564 | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## Jawaban Langsung untuk Pertanyaan Umum Konteks Panjang & Konkurensi

### 1. Berapa panjang konteks maksimum Llama 3.3 70B pada 1× L40S 48 GB dibanding 1× H100 80 GB?
- **Pada 1× [L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) 48 GB (INT4):** Base VRAM adalah **38.06 GB** (`35.30 GB` bobot + `2.76 GB` overhead), menyisakan `9.94 GB` untuk KV cache. Pada `327,680` byte/token (FP16 KV), kapasitas maksimum total KV adalah **32,571 token** (sedikit di bawah 1 prompt 32,768 token). Mengaktifkan **FP8 KV cache** menggandakan kapasitas menjadi **65,142 token** (dua permintaan konkuren 32K).
- **Pada 1× [H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) atau [A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) (INT4):** Sisa VRAM adalah `41.94 GB`, mendukung hingga **137,428 token** dengan FP16 KV (konteks penuh 128K single-user) atau **274,857 token** dengan FP8 KV (hingga 8 permintaan konkuren 32K).
- **Pada bobot FP8/INT8:** Base VRAM mencapai **75.13 GB**, sehingga satu GPU 80 GB hanya menyisakan **15,958 token** FP16 KV (atau **31,916 token** dengan FP8 KV). Untuk Llama 3.3 70B 8-bit konteks panjang, gunakan 1× [H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) 141 GB (**215,842 token** FP16 KV) atau 2× GPU 80 GB.

### 2. Apakah Qwen3-32B (INT4) bisa menjalankan konteks 32K pada RTX 4090 24 GB?
- **Tidak dengan FP16 KV cache:** Qwen3-32B INT4 memakai **18.22 GB** base VRAM, menyisakan `5.78 GB` pada [RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) 24 GB. Pada `262,144` byte/token (FP16 KV), batasnya adalah **23,674 token**.
- **Dua cara agar muat 32K+ konteks:** Aktifkan **FP8 KV cache** pada kartu 24 GB (maksimum **47,349 token**), atau naik ke [RTX 5090](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) 32 GB (**56,442 token** FP16 KV) atau [L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) 48 GB (**121,978 token** FP16 KV).

### 3. Berapa banyak permintaan konkuren 32K yang dapat dilayani gpt-oss-120b (INT4) pada 1× H100 80 GB vs 1× H200 141 GB?
- Karena `gpt-oss-120b` menggunakan KV cache yang ringkas (`73,728` byte/token pada FP16 KV) dan base VRAM `62.32 GB` pada INT4:
  - **1× H100 80 GB:** **257,483 token** pada FP16 KV (~7 permintaan konkuren 32K) atau **514,967 token** pada FP8 KV (~15 permintaan konkuren 32K).
  - **1× H200 141 GB:** **1,145,860 token** pada FP16 KV (~34 permintaan konkuren 32K).
  - **1× [B200](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4) 192 GB:** **1,888,601 token** pada FP16 KV (~57 permintaan konkuren 32K).

---

## Kalkulator Interaktif, Harga & Ketersediaan GPU

- **Kalkulator VRAM Interaktif:** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Sewa GPU CloudGPU:** [https://cloudgpu.app/id/rent-gpu](https://cloudgpu.app/id/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Informasi Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)
