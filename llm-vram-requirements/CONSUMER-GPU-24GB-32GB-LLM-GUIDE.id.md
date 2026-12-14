# Panduan Sizing LLM Open-Weight GPU Konsumen 24GB vs 32GB (RTX 4090 / RTX 5090) (2026)

[← Kembali ke README Dataset (ID)](./README.id.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Pemilihan GPU Tunggal (ID)](./GPU-TIER-SELECTION-GUIDE.id.md) | [Solusi OOM (ID)](./VRAM-OOM-TROUBLESHOOTING-GUIDE.id.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Pengembang yang memilih antara GPU tunggal **24 GB ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4))** dan **32 GB ([RTX 5090](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4))** ingin mengetahui secara pasti model LLM open-weight mana yang muat penuh di satu kartu pada konteks **8K** dan **32K** tanpa *offloading* ke CPU.

Seluruh angka di bawah ini berasal langsung dari **dataset 100 model LLM open-weight** kami (`open_llm_vram_dataset.csv`) dan **ringkasan kecocokan kelas GPU** (`open_llm_vram_gpu_fit_summary.csv`, concurrency = 1) menggunakan rumus yang dapat direproduksi: `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`.

---

## 1. Cakupan Dataset 100 Model: GPU Tunggal 24GB vs 32GB

| Kelas GPU | INT4 (8K) | INT4 (32K) | FP8 / INT8 (8K) | FP8 / INT8 (32K) | FP16 / BF16 (8K) | FP16 / BF16 (32K) |
|---|---|---|---|---|---|---|
| **24 GB (RTX 4090)** | **76 / 100** | **61 / 100** | 54 / 100 | 49 / 100 | 38 / 100 | 35 / 100 |
| **32 GB (RTX 5090)** | **77 / 100** | **76 / 100** | 59 / 100 | 58 / 100 | 42 / 100 | 38 / 100 |

- **Kesimpulan utama:** Naik dari 24 GB ke 32 GB membuka **+15 model tambahan pada 32K INT4** (`61 → 76`), memindahkan seluruh kelas **27B–32B** dari operasi terbatas 8K menjadi operasi penuh 32K pada satu GPU.

---

## 2. Model Open-Weight Populer di 24GB vs 32GB (INT4 / Q4)

| Model | Konteks 8K (GB) | Konteks 32K (GB) | Muat 24GB (RTX 4090)? | Muat 32GB (RTX 5090)? | Halaman VRAM Model |
|---|---|---|---|---|---|
| **Llama 3.1 8B** | **6.22** | **9.22** | Ya (8K & 32K) | Ya (8K & 32K) | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-8B** | **6.43** | **9.80** | Ya (8K & 32K) | Ya (8K & 32K) | [qwen3-8b](https://cloudgpu.app/vram/qwen3-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | **10.02** | **13.77** | Ya (8K & 32K) | Ya (8K & 32K) | [qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-14B** | **10.27** | **14.77** | Ya (8K & 32K) | Ya (8K & 32K) | [deepseek-r1-distill-qwen-14b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | **20.22** | **26.22** | 8K saja | **Ya (8K & 32K)** | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-Coder-32B** | **20.22** | **26.22** | 8K saja | **Ya (8K & 32K)** | [qwen2-5-coder-32b](https://cloudgpu.app/vram/qwen2-5-coder-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-32B** | **20.22** | **26.22** | 8K saja | **Ya (8K & 32K)** | [deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** | **19.26** | **30.88** | 8K saja | **Ya (8K & 32K)** | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. Deploy atau Cek Konteks & Konkurensi Kustom

- **Kalkulator VRAM GPU Interaktif (6 bahasa termasuk Bahasa Indonesia):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Kelas GPU Konsumen & Workstation:** [RTX 4090 (24GB)](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090 (32GB)](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S (48GB)](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
