# Panduan VRAM Model MoE (Mixture-of-Experts) & Mitos "Parameter Aktif" (2026)

[← Kembali ke Kartu Dataset Bahasa Indonesia](./README.id.md) | [English Version](./MOE-VRAM-GUIDE.md) | [Kalkulator VRAM Interaktif (ID)](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

Kami adalah **tim CloudGPU** ([cloudgpu.app](https://cloudgpu.app/id/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). Kesalahan paling umum saat men-deploy model MoE (*Mixture-of-Experts*) adalah menghitung kebutuhan VRAM dari **parameter aktif** (*Active Parameters*) alih-alih **total parameter** (*Total Parameters*).

**Kesimpulan utama:** **Parameter aktif menentukan kecepatan komputasi/inferensi, sedangkan total parameter menentukan konsumsi VRAM GPU.** Karena *router* dapat mengarahkan token ke *expert* mana pun, inferensi GPU kecepatan penuh mewajibkan **seluruh bobot expert tetap berada di VRAM**.

Seluruh angka di bawah ini diambil langsung dari **Dataset 100 LLM Open-Weight** (`open_llm_vram_dataset.csv`, konteks `32K`, `concurrency = 1`, FP16 KV Cache), menggunakan rumus yang sama dengan [Kalkulator VRAM CloudGPU](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4).

---

## 1. Matriks VRAM 12 Model MoE Open-Weight Populer (Konteks 32K, Concurrency = 1)

| Model MoE | Total Parameter | Arsitektur KV | FP16 / BF16 (GB) | FP8 / INT8 (GB) | INT4 / Q4 (GB) | Rekomendasi GPU INT4 @ 32K | Halaman VRAM Model |
|---|---:|---|---:|---:|---:|---|---|
| **Kimi K2 (1T MoE)** | 1000.0B | MLA | 2,103.14 | 1,053.14 | **528.14** | 4× B200 (768 GB) / 8× H100 (640 GB) | [/vram/kimi-k2](https://cloudgpu.app/vram/kimi-k2) |
| **DeepSeek-R1 (671B MoE)** | 671.0B | MLA | 1,412.24 | 707.69 | **355.42** | 2× B200 (384 GB) / 8× RTX 4090 48GB (384 GB) | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Llama 4 Maverick (17B×128E)** | 400.0B | GQA | 847.00 | 427.00 | **217.00** | 2× H200 (282 GB) / 4× H100 (320 GB) | [/vram/llama-4-maverick](https://cloudgpu.app/vram/llama-4-maverick) |
| **GLM-4.5 (355B MoE)** | 355.0B | GQA | 758.00 | 385.25 | **198.88** | 2× H200 (282 GB) / 4× H100 (320 GB) | [/vram/glm-4-5](https://cloudgpu.app/vram/glm-4-5) |
| **Qwen3-235B-A22B (MoE)** | 235.0B | GQA | 500.38 | 253.62 | **130.25** | 1× H200 (141 GB) / 2× H100 (160 GB) | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Mixtral 8x22B Instruct** | 141.0B | GQA | 304.10 | 156.05 | **82.03** | 1× H200 (141 GB) / 2× L40S (96 GB) | [/vram/mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b) |
| **GPT-OSS-120B (MoE)** | 116.8B | GQA | 248.53 | 125.89 | **64.57** | 1× A100 80GB / 1× H100 (80 GB) | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **Llama 4 Scout (17B×16E)** | 109.0B | GQA | 235.90 | 121.45 | **64.22** | 1× A100 80GB / 1× H100 (80 GB) | [/vram/llama-4-scout](https://cloudgpu.app/vram/llama-4-scout) |
| **GLM-4.5-Air (106B MoE)** | 106.0B | GQA | 229.35 | 118.05 | **62.40** | 1× A100 80GB / 1× H100 (80 GB) | [/vram/glm-4-5-air](https://cloudgpu.app/vram/glm-4-5-air) |
| **Mixtral 8x7B Instruct** | 46.7B | GQA | 103.07 | 54.04 | **29.52** | 1× RTX 5090 (32 GB) / 1× L40S (48 GB) | [/vram/mixtral-8x7b](https://cloudgpu.app/vram/mixtral-8x7b) |
| **Qwen3-30B-A3B (MoE)** | 30.5B | GQA | 68.05 | 36.02 | **20.01** | 1× RTX 4090 (24 GB) / 1× RTX 3090 (24 GB) | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **gpt-oss-20b (MoE)** | 21.0B | GQA | 46.60 | 24.55 | **13.53** | 1× RTX 4090 (24 GB) / 1× RTX 3090 (24 GB) | [/vram/gpt-oss-20b](https://cloudgpu.app/vram/gpt-oss-20b) |

---

## 2. Jawaban Langsung Pertanyaan MoE Populer

### Mengapa Qwen3-30B-A3B hanya mengaktifkan 3B parameter tetapi butuh 20,01 GB VRAM di INT4?
Karena seluruh **30,5B total parameter** harus dimuat ke VRAM: `15,25 GB` bobot + `3,00 GB` KV Cache + `1,76 GB` overhead = **20,01 GB** (muat di satu [RTX 4090 24 GB](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)).

### Bisakah Qwen3-235B-A22B berjalan di satu GPU?
Ya. Pada **INT4 @ 32K**, total VRAM adalah **130,25 GB**, yang muat di satu **141 GB H200** atau **192 GB B200**, atau **2× H100 (160 GB)**.

### Mengapa KV Cache DeepSeek-R1 (671B) pada 32K hanya 2,14 GB?
DeepSeek-R1 menggunakan **MLA (*Multi-Head Latent Attention*)** yang mengompresi KV Cache menjadi vektor laten berdimensi rendah. Namun bobot tetap mendominasi: **355,42 GB** (INT4), **707,69 GB** (FP8), dan **1.412,24 GB** (FP16).

---

## 3. Informasi Harga & Ketersediaan CloudGPU

CloudGPU menggunakan **penagihan per menit (minimum 1 menit, penagihan berhenti saat instance dihapus)**. Lihat harga terbaru di [/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) dan ketersediaan GPU real-time di [/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4).

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
