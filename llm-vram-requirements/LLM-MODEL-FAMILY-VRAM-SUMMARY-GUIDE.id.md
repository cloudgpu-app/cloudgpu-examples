# Ringkasan VRAM LLM Open-Weight per Keluarga Model (100 Model, Konteks 32K, 2026)

[← Kembali ke README Dataset (ID)](./README.id.md) | [Kalkulator VRAM GPU Interaktif (ID)](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [VRAM per Ukuran Parameter (ID)](./LLM-PARAM-TIER-VRAM-SUMMARY-GUIDE.id.md) | [Ringkasan Arsitektur Dense vs MoE (ID)](./LLM-ARCHITECTURE-VRAM-SUMMARY-GUIDE.id.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Berapa banyak VRAM GPU yang dibutuhkan setiap keluarga model *open-weight* utama pada **konteks 32K**? Dari **dataset 100 model open-weight** kami (`open_llm_vram_dataset.csv`), kami menghasilkan tabel ringkasan turunan 30 baris berdasarkan keluarga model ([`open_llm_vram_model_family_summary.csv`](./open_llm_vram_model_family_summary.csv) / [`.jsonl`](./open_llm_vram_model_family_summary.jsonl)) yang mencakup **Qwen (24), DeepSeek (12), Llama (11), Mistral / Mixtral (11), Gemma (7), Phi (6), GLM (4), GPT-OSS (2), Kimi (1), dan Model Open-Weight Lainnya (22)** pada presisi FP16, FP8, dan INT4 (`Total VRAM = Bobot + KV Cache + 1,0 GB + 5% × Bobot`, concurrency=1, FP16 KV cache).

---

## 1. Rentang VRAM INT4 / Q4 & Kecocokan GPU Tunggal per Keluarga Model (Konteks 32K)

| Keluarga Model | Jumlah Model | VRAM Min (GB) | VRAM Median (GB) | VRAM Maks (GB) | Muat di 24 GB | Muat di 48 GB | Muat di 80 GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen** | 24 | 1,63 | 14,73 | 260,75 | **15** | **20** | **22** |
| **DeepSeek** | 12 | 2,66 | 20,49 | 355,42 | **6** | **7** | **8** |
| **Llama** | 11 | 2,65 | 48,06 | 229,38 | **4** | **5** | **9** |
| **Mistral / Mixtral** | 11 | 8,81 | 18,60 | 82,03 | **8** | **9** | **10** |
| **Gemma** | 7 | 2,34 | 16,33 | 30,88 | **5** | **7** | **7** |
| **Phi** | 6 | 7,02 | 14,96 | 27,00 | **5** | **6** | **6** |
| **GLM** | 4 | 7,19 | 41,05 | 198,88 | **2** | **2** | **3** |
| **GPT-OSS** | 2 | 13,53 | 39,05 | 64,57 | **1** | **1** | **2** |
| **Kimi** | 1 | 528,14 | 528,14 | 528,14 | 0 | 0 | 0 |
| **Model Open-Weight Lainnya** | 22 | 4,83 | 10,86 | 51,95 | **15** | **20** | **22** |

---

## 2. Jawaban Langsung Pertanyaan VRAM per Keluarga Model

### Keluarga model open-weight mana yang 100% muat di satu GPU 48GB atau 80GB pada INT4 konteks 32K?
**Jawaban langsung:** Pada konteks 32K dengan presisi INT4, **semua 7 model Gemma** (maks `30,88 GB`) dan **semua 6 model Phi** (maks `27,00 GB`) muat di satu **GPU 48 GB** ([L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/id/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)). Pada satu **GPU 80 GB** ([A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)), **kedua model GPT-OSS** (20B & 120B, maks `64,57 GB`) dan **semua 22 Model Open-Weight Lainnya** (maks `51,95 GB`) juga muat 100%.

### Keluarga model mana yang menawarkan pilihan terbanyak untuk satu GPU 24GB (RTX 4090 / RTX 3090)?
**Jawaban langsung:** **Qwen** (`15 / 24` model muat di 24 GB pada INT4 32K), **Model Open-Weight Lainnya** (`15 / 22`), **Mistral / Mixtral** (`8 / 11`), **DeepSeek** (`6 / 12`, terutama varian R1-Distill dan Lite), **Gemma** (`5 / 7`), dan **Phi** (`5 / 6`). Model MoE berskala besar di keluarga DeepSeek, Qwen, Llama, GLM, dan Kimi memerlukan GPU 80GB+ atau klaster multi-GPU.

---

## 3. Sumber Daya CloudGPU Terkait

- **Kalkulator VRAM GPU Interaktif (6 bahasa termasuk Bahasa Indonesia):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Panduan Mendalam per Keluarga Model (ID):** [DeepSeek-R1](./DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.id.md) · [Qwen3](./QWEN3-FAMILY-VRAM-GUIDE.id.md) · [Llama 3 & 4](./LLAMA-3-AND-4-VRAM-GUIDE.id.md) · [Gemma 3 & Mistral](./GEMMA-3-AND-MISTRAL-VRAM-GUIDE.id.md) · [GPT-OSS](./GPT-OSS-120B-AND-20B-VRAM-GUIDE.id.md) · [GLM-4.5 & Kimi K2](./GLM-4-5-AND-KIMI-K2-VRAM-GUIDE.id.md)
- **Informasi Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
