# Panduan VRAM Reasoning LLM: DeepSeek-R1, QwQ-32B, Qwen3, GPT-OSS, Magistral & Phi-4 Reasoning (2026)

[← Kembali ke README (ID)](./README.id.md) | [English](./REASONING-LLM-VRAM-GUIDE.md) | [简体中文](./REASONING-LLM-VRAM-GUIDE.zh.md) | [日本語](./REASONING-LLM-VRAM-GUIDE.ja.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache / FP8 KV (ID)](./KV-CACHE-VRAM-GUIDE.id.md) | [Pemilihan GPU Tunggal (ID)](./GPU-TIER-SELECTION-GUIDE.id.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Model penalaran (*reasoning models*) menghasilkan jejak *chain-of-thought* (`<think>`) yang panjang—sering kali **8K hingga 32K+ token output per respons**—sebelum memberikan jawaban akhir. Karena token berpikir tersebut tetap berada di dalam KV cache selama proses generasi, menentukan ukuran VRAM pada **konteks 32K dan 128K** sangat penting untuk mencegah error kehabisan memori (OOM).

Seluruh angka di bawah ini diambil langsung dari **dataset 100 model open-weight** kami (`open_llm_vram_dataset.csv`), dihitung dengan rumus yang sama persis seperti [Kalkulator VRAM GPU CloudGPU](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`Total VRAM = Weights + KV Cache + 1 GB + 5% Weights`).

---

## 1. 12 Model Penalaran Open-Weight: Kebutuhan VRAM 32K & 128K (Concurrency = 1)

| Model Penalaran | Parameter | 32K INT4 (GB) | 32K INT8 (GB) | 32K FP16 (GB) | 128K INT4 (GB) | 128K INT8 (GB) | Halaman VRAM Khusus |
|---|---:|---:|---:|---:|---:|---:|---|
| **DeepSeek-R1 / R1-0528 (MoE)** | 671.0B | 355.42 | 707.69 | 1412.24 | 361.85 | 714.13 | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Qwen3-235B-A22B (MoE)** | 235.0B | 130.25 | 253.62 | 500.38 | 147.88 | 271.25 | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **GPT-OSS-120B (MoE)** | 116.8B | 64.57 | 125.89 | 248.53 | 71.32 | 132.64 | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **DeepSeek-R1-Distill-Llama-70B** | 70.6B | 48.06 | 85.13 | 159.26 | 78.06 | 115.13 | [/vram/deepseek-r1-distill-llama-70b](https://cloudgpu.app/vram/deepseek-r1-distill-llama-70b) |
| **QwQ-32B / R1-Distill-Qwen-32B** | 32.8B | 26.22 | 43.44 | 77.88 | 50.22 | 67.44 | [/vram/qwq-32b](https://cloudgpu.app/vram/qwq-32b) · [/vram/deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b) |
| **Qwen3-30B-A3B (MoE)** | 30.5B | 20.01 | 36.02 | 68.05 | 29.01 | 45.02 | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **Magistral Small 24B** | 24.0B | 18.60 | 31.20 | 56.40 | 33.60 | 46.20 | [/vram/magistral-small-24b](https://cloudgpu.app/vram/magistral-small-24b) |
| **gpt-oss-20b (MoE)** | 21.0B | 13.53 | 24.55 | 46.60 | 18.02 | 29.05 | [/vram/gpt-oss-20b](https://cloudgpu.app/vram/gpt-oss-20b) |
| **DeepSeek-R1-Distill-Qwen-14B** | 14.8B | 14.77 | 22.54 | 38.08 | 32.77 | 40.54 | [/vram/deepseek-r1-distill-qwen-14b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-14b) |
| **Phi-4 Reasoning (14B)** | 14.66B | 14.95 | 22.64 | 38.04 | 33.70 | 41.39 | [/vram/phi-4-reasoning](https://cloudgpu.app/vram/phi-4-reasoning) |
| **DeepSeek-R1-Distill-Llama-8B** | 8.0B | 9.20 | 13.40 | 21.80 | 21.20 | 25.40 | [/vram/deepseek-r1-distill-llama-8b](https://cloudgpu.app/vram/deepseek-r1-distill-llama-8b) |
| **DeepSeek-R1-Distill-Qwen-7B** | 7.6B | 6.74 | 10.73 | 18.71 | 11.99 | 15.98 | [/vram/deepseek-r1-distill-qwen-7b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-7b) |

---

## 2. Jawaban Langsung untuk Pertanyaan Umum VRAM Model Penalaran

### Berapa VRAM yang dibutuhkan QwQ-32B dan DeepSeek-R1-Distill-Qwen-32B untuk jejak berpikir panjang?
**Jawaban langsung:** Kedua model berbagi arsitektur Qwen2.5 32.8B. Pada **konteks 32K**, keduanya membutuhkan **26.22 GB** di **INT4** (muat pada 1× **32 GB [RTX 5090](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)** atau **48 GB [L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)**), **43.44 GB** di **INT8/FP8** (48 GB L40S), dan **77.88 GB** di **FP16** (80 GB [A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)). Pada **konteks 128K**, keduanya membutuhkan **50.22 GB** (INT4) atau **67.44 GB** (INT8/FP8), keduanya muat pada satu **GPU 80 GB**.

### Model penalaran mana saja yang muat pada 1× GPU 24 GB di konteks 32K atau 128K?
**Jawaban langsung:**
- **Pada konteks 32K (INT4, concurrency = 1):** **Qwen3-30B-A3B** (**20.01 GB**), **Magistral Small 24B** (**18.60 GB**), **Phi-4 Reasoning 14B** (**14.95 GB**), **DeepSeek-R1-Distill-Qwen-14B** (**14.77 GB**), dan **gpt-oss-20b** (**13.53 GB**) semuanya muat pada 1× **24 GB [RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)**.
- **Pada konteks 128K (INT4, concurrency = 1):** **gpt-oss-20b** (**18.02 GB**), **DeepSeek-R1-Distill-Llama-8B** (**21.20 GB**), dan **DeepSeek-R1-Distill-Qwen-7B** (**11.99 GB**) muat pada 1× **GPU 24 GB**.

### Mengapa VRAM DeepSeek-R1 (671B) hampir tidak bertambah antara konteks 32K dan 128K?
**Jawaban langsung:** DeepSeek-R1 menggunakan **Multi-head Latent Attention (MLA)**, yang mengompresi KV cache menjadi vektor laten berperingkat rendah (`kv_lora_rank = 512`, `qk_rope_head_dim = 64`). Berpindah dari **konteks 32K ke 128K** pada concurrency = 1 hanya menambah **6.43 GB** KV cache (**355.42 GB → 361.85 GB** pada INT4), sedangkan model GQA padat 70B seperti **DeepSeek-R1-Distill-Llama-70B** bertambah **30.00 GB** (**48.06 GB → 78.06 GB**).

---

## 3. Sumber Daya CloudGPU Terkait

- **Kalkulator VRAM Interaktif (6 bahasa):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Sewa GPU untuk Inferensi LLM & vLLM:** [Inferensi LLM](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Hosting vLLM](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Sewa GPU (ID)](https://cloudgpu.app/id/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Informasi Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
