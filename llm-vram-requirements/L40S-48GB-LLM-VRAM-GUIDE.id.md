# Panduan Sizing VRAM LLM Open-Weight untuk L40S (48GB) (2026)

[← Kembali ke README Dataset (ID)](./README.id.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [GPU Konsumen 24GB vs 32GB (ID)](./CONSUMER-GPU-24GB-32GB-LLM-GUIDE.id.md) | [H100 vs H200 vs B200 (ID)](./DATACENTER-GPU-H100-H200-B200-GUIDE.id.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Satu kartu **48 GB ([L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4))** menjembatani GPU konsumen 24–32 GB dan GPU data center 80 GB, menjalankan **85/100** model open-weight pada 8K INT4 dan **75/100** pada 32K FP8 di satu kartu.

Seluruh angka di bawah ini berasal langsung dari **dataset 100 model LLM open-weight** kami (`open_llm_vram_dataset.csv`) dan **ringkasan kecocokan kelas GPU** (`open_llm_vram_gpu_fit_summary.csv`, concurrency = 1) menggunakan rumus yang dapat direproduksi: `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`.

---

## 1. Cakupan 100 Model pada 1 GPU 48GB (L40S)

| Presisi | Konteks 8K | Konteks 32K | Konteks 128K |
|---|---|---|---|
| **INT4 / AWQ / Q4 (4-bit)** | **85 / 100** | **77 / 100** | **61 / 100** |
| **FP8 / INT8 (8-bit)** | **76 / 100** | **75 / 100** | 56 / 100 |
| **FP16 / BF16 (16-bit)** | 54 / 100 | 52 / 100 | 40 / 100 |

---

## 2. Model 27B–72B Populer pada 1× 48GB (L40S)

| Model | Presisi | Konteks 8K (GB) | Konteks 32K (GB) | Kecocokan 1× L40S (48GB) | Halaman VRAM Model |
|---|---|---|---|---|---|
| **Gemma 3 27B** | FP8 / INT8 | **33.64** | **45.27** | **Ya (8K & 32K)** | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | FP8 / INT8 | **37.44** | **43.44** | **Ya (8K & 32K)** | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-32B** | FP8 / INT8 | **37.44** | **43.44** | **Ya (8K & 32K)** | [deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** | INT4 / Q4 | **40.56** | 48.06 (butuh FP8 KV) | **Ya (8K; 32K dengan FP8 KV)** | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B** | INT4 / Q4 | **41.67** | 49.17 (butuh FP8 KV) | **Ya (8K; 32K dengan FP8 KV)** | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

- **Tips 70B INT4 pada 32K di 48GB:** Mengaktifkan `--kv-cache-dtype fp8` di vLLM memangkas memori KV cache 32K menjadi setengahnya, sehingga **Llama 3.3 70B INT4** dan **Qwen2.5-72B INT4** dapat berjalan aman di bawah 48 GB.

---

## 3. Deploy L40S atau Cek Beban Kerja Kustom

- **Kalkulator VRAM GPU Interaktif (6 bahasa termasuk Bahasa Indonesia):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Sewa L40S (48GB):** [https://cloudgpu.app/id/rent-l40s](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
