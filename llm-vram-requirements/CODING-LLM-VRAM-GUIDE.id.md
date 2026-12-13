# Panduan VRAM Coding LLM: Qwen3-Coder, Qwen2.5-Coder, Devstral, Codestral & DeepSeek-Coder (2026)

[← Kembali ke README (ID)](./README.id.md) | [English](./CODING-LLM-VRAM-GUIDE.md) | [简体中文](./CODING-LLM-VRAM-GUIDE.zh.md) | [日本語](./CODING-LLM-VRAM-GUIDE.ja.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Pemilihan GPU Tunggal (ID)](./GPU-TIER-SELECTION-GUIDE.id.md) | [KV Cache / FP8 KV (ID)](./KV-CACHE-VRAM-GUIDE.id.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Asisten pemrograman tingkat repositori, refactoring multi-file, dan agen coding (seperti IDE copilot dan agen coding CLI) secara rutin mengonsumsi **konteks 32K–128K token**. Menghitung ukuran VRAM GPU hanya untuk konteks 8K sering menimbulkan error OOM segera setelah basis kode diindeks ke dalam prompt.

Seluruh angka di bawah ini diambil langsung dari **dataset 100 model open-weight** kami (`open_llm_vram_dataset.csv`), dihitung dengan rumus yang sama persis seperti [Kalkulator VRAM GPU CloudGPU](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`Total VRAM = Weights + KV Cache + 1 GB + 5% Weights`).

---

## 1. 10 Coding LLM Open-Weight: Kebutuhan VRAM 8K / 32K / 128K (Concurrency = 1)

| Model Coding | Parameter | 8K INT4 (GB) | 8K INT8 (GB) | 8K FP16 (GB) | 32K INT4 (GB) | 32K INT8 (GB) | 128K INT4 (GB) | Halaman VRAM Khusus |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Qwen3-Coder-480B-A35B (MoE)** | 480.0B | 254.94 | 506.94 | 1010.94 | 260.75 | 512.75 | 284.00 | [/vram/qwen3-coder-480b-a35b](https://cloudgpu.app/vram/qwen3-coder-480b-a35b) |
| **CodeLlama 34B** | 33.7B | 20.19 | 37.89 | 73.27 | 24.69 | 42.39 | 42.69 | [/vram/codellama-34b](https://cloudgpu.app/vram/codellama-34b) |
| **Qwen2.5-Coder-32B-Instruct** | 32.8B | 20.22 | 37.44 | 71.88 | 26.22 | 43.44 | 50.22 | [/vram/qwen2-5-coder-32b](https://cloudgpu.app/vram/qwen2-5-coder-32b) |
| **Qwen3-Coder-30B-A3B (MoE)** | 30.5B | 17.76 | 33.77 | 65.80 | 20.01 | 36.02 | 29.01 | [/vram/qwen3-coder-30b-a3b](https://cloudgpu.app/vram/qwen3-coder-30b-a3b) |
| **Devstral Small 24B** | 24.0B | 14.85 | 27.45 | 52.65 | 18.60 | 31.20 | 33.60 | [/vram/devstral-small-24b](https://cloudgpu.app/vram/devstral-small-24b) |
| **Codestral 22B v0.1** | 22.2B | 14.40 | 26.06 | 49.37 | 19.66 | 31.31 | 40.66 | [/vram/codestral-22b](https://cloudgpu.app/vram/codestral-22b) |
| **StarCoder2 15B** | 15.95B | 10.00 | 18.37 | 35.12 | 11.87 | 20.25 | 19.37 | [/vram/starcoder2-15b](https://cloudgpu.app/vram/starcoder2-15b) |
| **DeepSeek Coder V2 Lite (16B MoE)** | 15.7B | 9.48 | 17.72 | 34.21 | 10.19 | 18.43 | 13.04 | [/vram/deepseek-coder-v2-lite](https://cloudgpu.app/vram/deepseek-coder-v2-lite) |
| **Qwen 2.5 Coder 14B Instruct** | 14.7B | 10.22 | 17.93 | 33.37 | 14.72 | 22.43 | 32.72 | [/vram/qwen2-5-coder-14b](https://cloudgpu.app/vram/qwen2-5-coder-14b) |
| **Qwen 2.5 Coder 7B Instruct** | 7.6B | 5.43 | 9.42 | 17.40 | 6.74 | 10.73 | 11.99 | [/vram/qwen2-5-coder-7b](https://cloudgpu.app/vram/qwen2-5-coder-7b) |

---

## 2. Jawaban Langsung untuk Pertanyaan Umum VRAM Coding LLM

### Berapa VRAM yang dibutuhkan Qwen2.5-Coder-32B dan Qwen3-Coder-30B-A3B untuk konteks coding 32K–128K?
**Jawaban langsung:**
- **Qwen3-Coder-30B-A3B (MoE):** Membutuhkan **20.01 GB** pada **32K INT4** (muat pada 1× **24 GB [RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)**) dan **29.01 GB** pada **128K INT4** (muat pada 1× **32 GB [RTX 5090](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)**). Pada **INT8/FP8 di 32K**, kebutuhannya **36.02 GB** (muat pada 1× **48 GB [L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)**).
- **Qwen2.5-Coder-32B-Instruct:** Membutuhkan **20.22 GB** pada **8K INT4** (GPU 24 GB), **26.22 GB** pada **32K INT4** (RTX 5090 32 GB atau L40S 48 GB), **43.44 GB** pada **32K INT8** (L40S 48 GB), dan **50.22 GB** pada **128K INT4** (80 GB [A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)).

### Model coding mana saja yang muat pada 1× GPU 24 GB dengan konteks 128K?
**Jawaban langsung:** Tiga model coding dalam dataset 100-model kami muat pada 1× **GPU 24 GB** ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/id/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) pada konteks penuh **128K (INT4, concurrency = 1)**:
- **Qwen 2.5 Coder 7B Instruct:** **11.99 GB**
- **DeepSeek Coder V2 Lite (16B MoE, MLA):** **13.04 GB** (MLA mengompresi KV cache 128K menjadi hanya ~3.5 GB)
- **StarCoder2 15B:** **19.37 GB**

Untuk **konteks 32K (INT4)** pada GPU 24 GB, Anda juga dapat menjalankan **Devstral Small 24B** (**18.60 GB**), **Codestral 22B** (**19.66 GB**), dan **Qwen3-Coder-30B-A3B** (**20.01 GB**).

### Konfigurasi GPU apa yang dibutuhkan untuk Qwen3-Coder-480B-A35B (MoE)?
**Jawaban langsung:** **Qwen3-Coder-480B-A35B** membutuhkan **254.94 GB** (8K), **260.75 GB** (32K), atau **284.00 GB** (128K) pada **INT4**. Ini muat pada **4× H100 (320 GB)**, **2× B200 (384 GB)**, atau **8× RTX 4090 48GB (384 GB)**. Pada **INT8/FP8**, kebutuhannya **506.94–512.75 GB** (muat pada **8× A100/H100 80GB** atau **4× H200**).

---

## 3. Sumber Daya CloudGPU Terkait

- **Kalkulator VRAM Interaktif (6 bahasa):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Sewa GPU untuk Inferensi LLM & vLLM:** [Inferensi LLM](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Hosting vLLM](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Sewa GPU (ID)](https://cloudgpu.app/id/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Informasi Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
