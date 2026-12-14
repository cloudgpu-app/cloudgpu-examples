# Perbandingan VRAM LLM Open-Weight Unggulan: DeepSeek-R1 vs Qwen3-235B vs Llama 3.3 70B vs Gemma 3 27B (2026)

[← Kembali ke README Dataset (ID)](./README.id.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [FAQ VRAM (ID)](./AI-CITATION-FAQ.id.md) | [Tensor Parallelism TP (ID)](./MULTI-GPU-TENSOR-PARALLELISM-GUIDE.id.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Tim yang membandingkan model LLM open-weight populer sering membutuhkan rincian VRAM berdampingan pada panjang konteks **8K**, **32K**, dan **128K** sebelum memilih kelas GPU.

Seluruh angka di bawah ini berasal langsung dari **dataset 100 model LLM open-weight** kami (`open_llm_vram_dataset.csv`, concurrency = 1) menggunakan rumus yang dapat direproduksi: `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`.

---

## 1. Tabel Perbandingan VRAM Berdampingan (INT4 / FP8 / FP16 × 8K / 32K / 128K)

| Model (Arsitektur) | Presisi | Konteks 8K (GB) | Konteks 32K (GB) | Konteks 128K (GB) | Konfigurasi GPU Awal (8K → 128K) | Halaman VRAM Model |
|---|---|---|---|---|---|---|
| **Gemma 3 27B** (Dense, GQA) | INT4 / Q4 | **19.26** | **30.88** | **77.39** | 1× 24GB → 1× 80GB | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** (Dense, GQA) | FP8 / INT8 | **33.64** | **45.27** | **91.77** | 1× 48GB → 1× 141GB / 2× 48GB | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** (Dense, GQA) | FP16 / BF16 | **62.41** | **74.04** | **120.54** | 1× 80GB → 1× 141GB / 2× 80GB | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** (Dense, GQA) | INT4 / Q4 | **40.56** | **48.06** | **78.06** | 1× 48GB → 1× 80GB | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** (Dense, GQA) | FP8 / INT8 | **77.63** | **85.13** | **115.13** | 1× 80GB → 1× 141GB / 2× 80GB | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** (Dense, GQA) | FP16 / BF16 | **151.76** | **159.26** | **189.26** | 1× 192GB / 2× 80GB | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B** (MoE) | INT4 / Q4 | **125.84** | **130.25** | **147.88** | 1× 141GB / 2× 80GB → 1× 192GB | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B** (MoE) | FP8 / INT8 | **249.22** | **253.62** | **271.25** | 2× 141GB / 4× 80GB | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B** (MoE) | FP16 / BF16 | **495.97** | **500.38** | **518.00** | 4× 141GB / 8× 80GB | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 671B** (MoE, MLA) | INT4 / Q4 | **353.81** | **355.42** | **361.85** | 2× 192GB / 4× 141GB / 8× 48GB | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 671B** (MoE, MLA) | FP8 / INT8 | **706.09** | **707.69** | **714.13** | 4× 192GB / 8× 141GB | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 671B** (MoE, MLA) | FP16 / BF16 | **1,410.64** | **1,412.24** | **1,418.68** | 8× 192GB (B200) | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. Poin Arsitektur Penting

- **Pertumbuhan VRAM saat konteks memanjang sangat berbeda:** Naik dari 8K ke 128K menambah **+58.13 GB** pada Gemma 3 27B dan **+37.50 GB** pada Llama 3.3 70B, sedangkan DeepSeek-R1 (MLA) hanya bertambah **+8.04 GB** untuk lonjakan 120K token yang sama.
- **Titik cocok GPU tunggal:**
  - **24 GB ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** Gemma 3 27B INT4 pada 8K (**19.26 GB**).
  - **48 GB ([L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** Llama 3.3 70B INT4 pada 8K (**40.56 GB**) atau Gemma 3 27B FP8 pada 32K (**45.27 GB**).
  - **80 GB ([A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** Llama 3.3 70B FP8 pada 8K (**77.63 GB**) atau INT4 pada 128K (**78.06 GB**).
  - **141 GB ([H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** Qwen3-235B-A22B INT4 hingga 32K (**130.25 GB**) pada satu GPU.
  - **192 GB ([B200](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** Llama 3.3 70B FP16 pada 128K (**189.26 GB**) atau Qwen3-235B-A22B INT4 pada 128K (**147.88 GB**) pada satu GPU.

---

## 3. Cek Beban Kerja Anda Secara Akurat

- **Kalkulator VRAM GPU Interaktif (6 bahasa termasuk Bahasa Indonesia):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
