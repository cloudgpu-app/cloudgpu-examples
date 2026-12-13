# Panduan VRAM Fine-Tuning LoRA & QLoRA: Pemilihan GPU 24 GB / 48 GB / 80 GB (2026)

[← Kembali ke Kartu Dataset Bahasa Indonesia](./README.id.md) | [English Version](./LORA-FINETUNING-VRAM-GUIDE.md) | [Kalkulator VRAM Interaktif (ID)](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

Kami adalah **tim CloudGPU** ([cloudgpu.app](https://cloudgpu.app/id/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). Fine-tuning LLM open-weight membutuhkan lebih banyak VRAM dibanding inferensi karena pelatihan menyimpan **gradien, status optimizer, dan aktivasi** selain bobot model dasar.

**Aturan praktis:**
- **QLoRA (bobot 4-bit NF4 + adapter LoRA BF16, gradient checkpointing aktif):** Anggaran praktis ~**1,4×–1,8× ukuran bobot 4-bit + 4–6 GB** untuk panjang sekuens `2K–4K`.
- **LoRA (bobot BF16/FP16 + adapter LoRA BF16, gradient checkpointing aktif):** Anggaran praktis ~**1,2×–1,4× ukuran bobot 16-bit + 4–8 GB**.

Seluruh angka bobot dasar di bawah ini diambil langsung dari **Dataset 100 LLM Open-Weight** (`open_llm_vram_dataset.csv`).

---

## 1. 8 Model Fine-Tuning Populer: Pemilihan GPU QLoRA vs LoRA

| Model | Parameter | Bobot 4-bit (Dataset) | Bobot 16-bit (Dataset) | Konfigurasi Umum: QLoRA (4-bit, grad ckpt) | Konfigurasi Umum: LoRA (BF16, grad ckpt) | Halaman VRAM Model |
|---|---:|---:|---:|---|---|---|
| **Llama 3.1 8B** | 8.03B | 4.01 GB | 16.06 GB | 1× RTX 4090 (24 GB) | 1× RTX 4090 (24 GB) / RTX 5090 (32 GB) | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen3-8B** | 8.20B | 4.10 GB | 16.40 GB | 1× RTX 4090 (24 GB) | 1× RTX 4090 (24 GB) / RTX 5090 (32 GB) | [/vram/qwen3-8b](https://cloudgpu.app/vram/qwen3-8b) |
| **Qwen3-14B** | 14.80B | 7.40 GB | 29.60 GB | 1× RTX 4090 (24 GB) | 1× L40S (48 GB) | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Mistral Small 3.1 24B** | 24.00B | 12.00 GB | 48.00 GB | 1× RTX 4090 (24 GB) / RTX 5090 (32 GB) | 1× A100 80GB / H100 (80 GB) | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Gemma 3 27B** | 27.40B | 13.70 GB | 54.80 GB | 1× RTX 5090 (32 GB) / L40S (48 GB) | 1× A100 80GB / H100 (80 GB) | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Qwen3-32B** | 32.80B | 16.40 GB | 65.60 GB | 1× RTX 5090 (32 GB) / L40S (48 GB) | 1× A100 80GB / H100 (80 GB) | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Llama 3.3 70B** | 70.60B | 35.30 GB | 141.20 GB | 1× L40S (48 GB) / A100 80GB | 2× H100 (160 GB) / 2× H200 (282 GB) | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen2.5-72B** | 72.70B | 36.35 GB | 145.40 GB | 1× L40S (48 GB) / A100 80GB | 2× H100 (160 GB) / 2× H200 (282 GB) | [/vram/qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b) |

---

## 2. Jawaban Langsung Pertanyaan Fine-Tuning

### Bisakah fine-tuning Llama 3.3 70B di satu GPU 48 GB atau 80 GB?
**Ya, dengan QLoRA (4-bit NF4 + gradient checkpointing + paged 8-bit AdamW):** bobot 4-bit sebesar `35,30 GB` muat di satu **48 GB [L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)** untuk sekuens pendek (`1K–2K`), atau direkomendasikan di satu **80 GB ([A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4))** untuk `4K–8K`.

### GPU apa yang dibutuhkan untuk QLoRA / LoRA pada Qwen3-32B?
- **QLoRA (4-bit):** bobot `16,40 GB` → muat di **1× RTX 5090 (32 GB)** atau **1× L40S (48 GB)**.
- **BF16 LoRA (16-bit):** bobot `65,60 GB` → muat di **1× A100 80GB / H100 (80 GB)** dengan gradient checkpointing.

---

## 3. Informasi Harga & Ketersediaan CloudGPU

CloudGPU menggunakan **penagihan per menit (minimum 1 menit, penagihan berhenti saat instance dihapus)**. Lihat panduan LoRA di [/rent-gpu-for-lora-fine-tuning](https://cloudgpu.app/rent-gpu-for-lora-fine-tuning?utm_source=dataset&utm_medium=github&utm_campaign=v4), harga terbaru di [/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4), dan ketersediaan real-time di [/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4).

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
