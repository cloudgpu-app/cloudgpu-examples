# Benchmark Penghematan VRAM FP8 vs FP16 KV Cache (100 LLM Open-Weight, 2026)

[← Kembali ke README Bahasa Indonesia](./README.id.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Penskalaan Konkurensi & Batch](./BATCH-CONCURRENCY-VRAM-SCALING-GUIDE.id.md) | [Panduan KV Cache & FP8 KV](./KV-CACHE-VRAM-GUIDE.id.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Mengkuantisasi KV cache dari **FP16** ke **FP8** (`--kv-cache-dtype fp8` di vLLM / SGLang) memangkas penggunaan memori KV cache sebesar **50%** tanpa mengubah bobot model. Di seluruh **dataset 100 model open-weight** kami pada **concurrency = 4**, mengaktifkan FP8 KV cache membuka hingga **+21 model tambahan pada satu GPU 80GB (128K FP8)** dan **+20 model tambahan pada satu GPU 24GB (32K INT4)**.

Semua angka di bawah diambil langsung dari `open_llm_vram_concurrency_summary.csv` (36 baris: 6 kelas GPU × 3 presisi × 2 panjang konteks, dihitung dari `open_llm_vram_concurrency_fp8kv.csv`).

---

## 1. Model Tambahan yang Terbuka di 1× GPU dengan FP8 KV Cache (`concurrency = 4`)

| Kelas GPU Tunggal | 32K INT4 (FP16 KV → FP8 KV) | 32K FP8 (FP16 KV → FP8 KV) | 128K FP8 (FP16 KV → FP8 KV) | Sewa GPU |
|---|---|---|---|---|
| **24 GB (RTX 4090)** | 36 → **56** (**+20**) | 27 → **39** (**+12**) | 6 → **16** (**+10**) | [rent-rtx-4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **32 GB (RTX 5090)** | 45 → **62** (**+17**) | 39 → **50** (**+11**) | 8 → **21** (**+13**) | [rent-rtx-5090](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **48 GB (L40S)** | 61 → **76** (**+15**) | 56 → **61** (**+5**) | 19 → **36** (**+17**) | [rent-l40s](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **80 GB (H100 / A100)** | 85 → **88** (**+3**) | 75 → **77** (**+2**) | 36 → **57** (**+21**) | [rent-h100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [rent-a100-80gb](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **141 GB (H200)** | 90 → **91** (**+1**) | 88 → **88** (+0) | 60 → **75** (**+15**) | [rent-h200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **192 GB (B200)** | 91 → **91** (+0) | 90 → **90** (+0) | 72 → **87** (**+15**) | [rent-b200](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. Skenario dengan Dampak FP8 KV Cache Terbesar

- **GPU konsumen 24–32 GB pada konteks 32K:** Pada `concurrency=4, 32K INT4`, FP8 KV membuka **+20 model di 24 GB** dan **+17 model di 32 GB**, mengubah konfigurasi single-user menjadi deployment 4 pengguna pada kartu yang sama.
- **GPU data-center 80–192 GB pada konteks 128K:** Pada `concurrency=4, 128K FP8`, KV cache mendominasi total VRAM; FP8 KV membuka **+21 model di 80 GB**, **+15 di 141 GB**, dan **+15 di 192 GB**.

---

## 3. Verifikasi Beban Kerja & Deploy

- **Kalkulator VRAM GPU Interaktif (6 bahasa termasuk Bahasa Indonesia):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
