# Panduan VRAM Small LLM (1B–14B) Konkurensi Tinggi untuk GPU 24 GB & 32 GB (2026)

[← Kembali ke README (ID)](./README.id.md) | [English](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.md) | [简体中文](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.zh.md) | [日本語](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.ja.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache / FP8 KV (ID)](./KV-CACHE-VRAM-GUIDE.id.md) | [Pemilihan GPU Tunggal (ID)](./GPU-TIER-SELECTION-GUIDE.id.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). LLM open-weight berukuran kecil (1B–14B parameter) memiliki ukuran bobot yang sangat kecil (0.5–7.4 GB pada INT4), sehingga kebutuhan VRAM GPU-nya sering kali diremehkan saat melayani **konteks panjang dengan konkurensi tinggi**. Pada **konteks 32K–128K dengan 4 pengguna konkuren**, KV cache dapat melampaui ukuran bobot model hingga **5× sampai 30×**.

Seluruh angka di bawah ini diambil langsung dari **dataset 100 model open-weight** kami (`open_llm_vram_concurrency_fp8kv.csv`), dihitung dengan rumus yang sama persis seperti [Kalkulator VRAM GPU CloudGPU](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`Total VRAM = Weights + KV Cache + 1 GB + 5% Weights`).

---

## 1. 10 Small LLM (1B–14B) pada Concurrency = 4 (Bobot INT4, FP16 vs FP8 KV)

| Small LLM | Parameter | Bobot INT4 (GB) | Total 32K FP16 KV | Total 32K FP8 KV | Total 128K FP16 KV | Total 128K FP8 KV | Halaman VRAM Khusus |
|---|---:|---:|---:|---:|---:|---:|---|
| **Qwen3-14B** | 14.8B | 7.40 | 28.77 GB | **18.77 GB** | 88.77 GB | 48.77 GB | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Phi-4 Reasoning (14B)** | 14.66B | 7.33 | 33.70 GB | **21.20 GB** | 108.70 GB | 58.70 GB | [/vram/phi-4-reasoning](https://cloudgpu.app/vram/phi-4-reasoning) |
| **Gemma 3 12B** | 12.2B | 6.10 | 55.41 GB | 31.41 GB | 199.41 GB | 103.41 GB | [/vram/gemma-3-12b](https://cloudgpu.app/vram/gemma-3-12b) |
| **Qwen3-8B** | 8.2B | 4.10 | **23.30 GB** | **14.30 GB** | 77.30 GB | 41.30 GB | [/vram/qwen3-8b](https://cloudgpu.app/vram/qwen3-8b) |
| **Llama 3.1 8B Instruct** | 8.03B | 4.01 | **21.22 GB** | **13.22 GB** | 69.22 GB | 37.22 GB | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen 2.5 7B Instruct** | 7.6B | 3.80 | **11.99 GB** | **8.49 GB** | 32.99 GB | **18.99 GB** | [/vram/qwen2-5-7b](https://cloudgpu.app/vram/qwen2-5-7b) |
| **Gemma 3 4B** | 4.3B | 2.15 | **20.26 GB** | **11.76 GB** | 71.26 GB | 37.26 GB | [/vram/gemma-3-4b](https://cloudgpu.app/vram/gemma-3-4b) |
| **Qwen3-4B** | 4.0B | 2.00 | **21.10 GB** | **12.10 GB** | 75.10 GB | 39.10 GB | [/vram/qwen3-4b](https://cloudgpu.app/vram/qwen3-4b) |
| **Llama 3.2 3B Instruct** | 3.21B | 1.60 | **16.69 GB** | **9.69 GB** | 58.69 GB | 30.69 GB | [/vram/llama-3-2-3b](https://cloudgpu.app/vram/llama-3-2-3b) |
| **Gemma 3 1B Instruct** | 1.0B | 0.50 | **4.78 GB** | **3.15 GB** | **14.53 GB** | **8.03 GB** | [/vram/gemma-3-1b](https://cloudgpu.app/vram/gemma-3-1b) |

*Angka cetak tebal muat pada 1× **GPU 24 GB** ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/id/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)).*

---

## 2. Jawaban Langsung untuk Pertanyaan Umum Konkurensi Small LLM

### Apakah satu GPU 24 GB (RTX 4090) bisa melayani 4 pengguna konkuren pada Qwen3-14B atau Phi-4 Reasoning di konteks 32K?
**Jawaban langsung:** Ya—dengan **FP8 KV cache** aktif (`--kv-cache-dtype fp8` di vLLM / SGLang) dan **bobot INT4**:
- **Qwen3-14B (32K, concurrency = 4):** Turun dari **28.77 GB** (FP16 KV) menjadi **18.77 GB** (FP8 KV), muat lega pada 1× **24 GB [RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)**.
- **Phi-4 Reasoning 14B (32K, concurrency = 4):** Turun dari **33.70 GB** (FP16 KV) menjadi **21.20 GB** (FP8 KV), muat pada 1× **GPU 24 GB**.

### Model 7B–8B mana yang sanggup menangani konteks 128K dengan 4 pengguna konkuren pada 1× GPU 24 GB?
**Jawaban langsung:** **Qwen 2.5 7B Instruct** (bobot INT4 + FP8 KV) hanya membutuhkan **18.99 GB** total VRAM untuk **4 sesi konkuren 128K**—muat pada 1× **GPU 24 GB**. Sebaliknya, **Llama 3.1 8B** (**37.22 GB**) dan **Qwen3-8B** (**41.30 GB**) memerlukan **GPU 48 GB** ([L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)) untuk beban kerja 128K concurrency = 4 yang sama bahkan dengan FP8 KV.

### Mengapa Gemma 3 12B membutuhkan lebih banyak VRAM dibanding Qwen3-14B pada konkurensi tinggi?
**Jawaban langsung:** Meskipun **Gemma 3 12B** memiliki bobot INT4 lebih kecil (**6.10 GB** vs **7.40 GB** untuk Qwen3-14B), tata letak atensi GQA-nya menggunakan lebih banyak KV head/lapisan per token. Pada **konteks 32K dan concurrency = 4**, Gemma 3 12B membutuhkan **55.41 GB** dengan FP16 KV (atau **31.41 GB** dengan FP8 KV, muat pada **32 GB [RTX 5090](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)**), dibanding **28.77 GB** / **18.77 GB** untuk Qwen3-14B.

---

## 3. Sumber Daya CloudGPU Terkait

- **Kalkulator VRAM Interaktif (6 bahasa):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Sewa GPU untuk Inferensi LLM & vLLM:** [Inferensi LLM](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Hosting vLLM](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Sewa GPU (ID)](https://cloudgpu.app/id/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Informasi Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
