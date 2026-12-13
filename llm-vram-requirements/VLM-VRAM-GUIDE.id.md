# Panduan VRAM Vision-Language Model (VLM): Qwen2.5-VL, InternVL3, Gemma 3, Llama 4 & LLaVA (2026)

[← Kembali ke README (ID)](./README.id.md) | [English](./VLM-VRAM-GUIDE.md) | [简体中文](./VLM-VRAM-GUIDE.zh.md) | [日本語](./VLM-VRAM-GUIDE.ja.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Pemilihan GPU Tunggal (ID)](./GPU-TIER-SELECTION-GUIDE.id.md) | [KV Cache / FP8 KV (ID)](./KV-CACHE-VRAM-GUIDE.id.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Model Multimodal Vision-Language (VLM) menggabungkan *language backbone* dengan *vision encoder*. Karena gambar beresolusi tinggi, dokumen multi-halaman, dan frame video berkembang menjadi ratusan hingga ribuan token visual, **konteks 32K** sering kali menjadi baseline VRAM yang lebih realistis daripada 8K untuk beban kerja VLM produksi.

Seluruh angka di bawah ini diambil langsung dari **dataset 100 model open-weight** kami (`open_llm_vram_dataset.csv`), dihitung dengan rumus yang sama persis seperti [Kalkulator VRAM GPU CloudGPU](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`Total VRAM = Weights + KV Cache + 1 GB + 5% Weights`).

---

## 1. Kebutuhan VRAM 12 VLM Open-Weight (Konteks 8K & 32K, Concurrency = 1)

| Model VLM | Parameter | 8K INT4 (GB) | 8K INT8 (GB) | 8K FP16 (GB) | 32K INT4 (GB) | 32K INT8 (GB) | 32K FP16 (GB) | Halaman VRAM Khusus |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Llama 4 Maverick (17B×128E)** | 400.0B | 212.50 | 422.50 | 842.50 | 217.00 | 427.00 | 847.00 | [/vram/llama-4-maverick](https://cloudgpu.app/vram/llama-4-maverick) |
| **Llama 4 Scout (17B×16E)** | 109.0B | 59.73 | 116.95 | 231.40 | 64.22 | 121.45 | 235.90 | [/vram/llama-4-scout](https://cloudgpu.app/vram/llama-4-scout) |
| **InternVL3 78B** | 78.0B | 44.45 | 85.40 | 167.30 | 51.95 | 92.90 | 174.80 | [/vram/internvl3-78b](https://cloudgpu.app/vram/internvl3-78b) |
| **Qwen2.5-VL 72B Instruct** | 73.4B | 42.04 | 80.57 | 157.64 | 49.54 | 88.07 | 165.14 | [/vram/qwen2-5-vl-72b](https://cloudgpu.app/vram/qwen2-5-vl-72b) |
| **LLaVA 1.6 34B** | 34.8B | 21.14 | 39.41 | 75.95 | 26.77 | 45.04 | 81.58 | [/vram/llava-1-6-34b](https://cloudgpu.app/vram/llava-1-6-34b) |
| **Qwen2.5-VL 32B Instruct** | 33.5B | 20.59 | 38.17 | 73.35 | 26.59 | 44.17 | 79.35 | [/vram/qwen2-5-vl-32b](https://cloudgpu.app/vram/qwen2-5-vl-32b) |
| **Gemma 3 27B IT** | 27.4B | 19.26 | 33.64 | 62.41 | 30.88 | 45.27 | 74.04 | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Pixtral 12B** | 12.4B | 8.76 | 15.27 | 28.29 | 12.51 | 19.02 | 32.04 | [/vram/pixtral-12b](https://cloudgpu.app/vram/pixtral-12b) |
| **Gemma 3 12B** | 12.2B | 10.40 | 16.81 | 29.62 | 19.41 | 25.81 | 38.62 | [/vram/gemma-3-12b](https://cloudgpu.app/vram/gemma-3-12b) |
| **Qwen2.5-VL 7B Instruct** | 8.3B | 5.79 | 10.15 | 18.87 | 7.11 | 11.46 | 20.18 | [/vram/qwen2-5-vl-7b](https://cloudgpu.app/vram/qwen2-5-vl-7b) |
| **InternVL3 8B** | 8.1B | 5.69 | 9.94 | 18.45 | 7.00 | 11.25 | 19.76 | [/vram/internvl3-8b](https://cloudgpu.app/vram/internvl3-8b) |
| **Gemma 3 4B** | 4.3B | 4.32 | 6.58 | 11.09 | 7.51 | 9.77 | 14.28 | [/vram/gemma-3-4b](https://cloudgpu.app/vram/gemma-3-4b) |

*Catatan: Buffer pra-pemrosesan gambar dan aktivasi vision encoder menambah sedikit margin runtime di atas bobot language backbone dan KV cache. Saat melayani batch multi-gambar atau OCR resolusi tinggi di vLLM atau SGLang, sisakan minimal 10–15% headroom VRAM atau hitung ukuran untuk konteks 32K.*

---

## 2. Jawaban Langsung untuk Pertanyaan Umum VRAM VLM

### Berapa VRAM yang dibutuhkan Qwen2.5-VL 72B atau InternVL3 78B?
**Jawaban langsung:**
- **Qwen2.5-VL 72B Instruct (73.4B):** Membutuhkan **42.04 GB** (8K) hingga **49.54 GB** (32K) pada **INT4**, **80.57–88.07 GB** pada **INT8/FP8**, dan **157.64–165.14 GB** pada **FP16**. Untuk serving GPU tunggal pada konteks 32K, gunakan **GPU 80 GB** ([A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) untuk INT4, atau **141 GB [H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** untuk INT8/FP8.
- **InternVL3 78B (78.0B):** Membutuhkan **44.45 GB** (8K) hingga **51.95 GB** (32K) pada **INT4**, **85.40–92.90 GB** pada **INT8/FP8**, dan **167.30–174.80 GB** pada **FP16**.

### VLM mana yang muat pada 1× GPU 24 GB (RTX 4090) vs GPU 32 GB / 48 GB?
**Jawaban langsung:**
- **24 GB ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** Menjalankan **Qwen2.5-VL 7B** (20.18 GB) dan **InternVL3 8B** (19.76 GB) dalam **FP16 penuh di 32K**, **Pixtral 12B** dalam **INT8 di 32K** (19.02 GB), serta **Qwen2.5-VL 32B** (20.59 GB) / **Gemma 3 27B IT** (19.26 GB) dalam **INT4 di 8K**.
- **32 GB ([RTX 5090](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** Membuka **Qwen2.5-VL 32B** (26.59 GB), **LLaVA 1.6 34B** (26.77 GB), dan **Gemma 3 27B IT** (30.88 GB) dalam **INT4 pada konteks penuh 32K** di satu kartu.
- **48 GB ([L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** Menjalankan **Qwen2.5-VL 32B** (44.17 GB), **LLaVA 1.6 34B** (45.04 GB), dan **Gemma 3 27B IT** (45.27 GB) dalam **INT8/FP8 di 32K**, atau **Qwen2.5-VL 72B** (42.04 GB) dalam **INT4 di 8K**.

### Bisakah Llama 4 Scout (109B) berjalan pada satu GPU?
**Jawaban langsung:** Ya. **Llama 4 Scout (109B MoE)** membutuhkan **59.73 GB** (8K) hingga **64.22 GB** (32K) pada **INT4**, yang muat pada 1× **GPU 80 GB** ([A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) atau [H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)). Pada **INT8/FP8**, kebutuhannya **116.95–121.45 GB**, muat pada 1× **141 GB [H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)**.

---

## 3. Sumber Daya CloudGPU Terkait

- **Kalkulator VRAM Interaktif (6 bahasa):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Sewa GPU untuk Inferensi LLM:** [Inferensi LLM](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Sewa GPU (ID)](https://cloudgpu.app/id/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Informasi Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
