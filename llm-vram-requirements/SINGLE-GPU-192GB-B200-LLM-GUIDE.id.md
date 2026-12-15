# Panduan LLM GPU Tunggal 192GB B200: Kapasitas Konteks Panjang FP16 70B & FP8 123B–141B (2026)

[← Kembali ke README Dataset (ID)](./README.id.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Panduan GPU Tunggal 141GB H200](./SINGLE-GPU-141GB-H200-LLM-GUIDE.id.md) | [Panduan H100 vs H200 vs B200](./DATACENTER-GPU-H100-H200-B200-GUIDE.id.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Satu unit **NVIDIA B200 192GB** menyediakan **192 GB HBM3e VRAM**, memungkinkan deployment **1× GPU** untuk **model 70B–72B dalam FP16/BF16 penuh pada konteks 32K**, **Mistral Large 123B dan Mixtral 8x22B (141B MoE) dalam FP8 pada konteks 128K**, serta **Qwen3-235B-A22B dalam INT4 pada konteks 128K** tanpa memerlukan tensor parallelism multi-GPU.

Seluruh angka di bawah ini diambil langsung dari **dataset 100 model open-weight** kami (`open_llm_vram_dataset.csv`, single-user, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. Berapa Banyak dari 100 LLM Open-Weight yang Muat di 1× 192GB B200?

| Presisi | Konteks 8K (≤ 192 GB) | Konteks 32K (≤ 192 GB) | Konteks 128K (≤ 192 GB) | Selisih vs 1× 141GB H200 (32K) |
|---|---|---|---|---|
| **INT4 / AWQ / GPTQ (4-bit)** | **92 / 100** | **91 / 100** | **91 / 100** | +0 model (+1 pada 8K/128K) |
| **FP8 / INT8 (8-bit)** | **90 / 100** | **90 / 100** | **90 / 100** | +2 model |
| **FP16 / BF16 (16-bit)** | **85 / 100** | **85 / 100** | **82 / 100** | +8 model |

---

## 2. Model Representatif 70B–235B yang Dapat Dijalankan di 1× 192GB B200

| Model | INT4 128K (GB) | FP8 32K (GB) | FP8 128K (GB) | FP16 8K (GB) | FP16 32K (GB) | Ringkasan Kesesuaian 1× 192GB B200 | Halaman VRAM Khusus |
|---|---|---|---|---|---|---|---|
| **Llama 3.3 70B Instruct** | **78.06** | **85.13** | **115.13** | **151.76** | **159.26** | Muat FP16 penuh hingga 32K & FP8 128K pada 1× B200 | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B-Instruct** | **79.17** | **87.34** | **117.34** | **156.17** | **163.67** | Muat FP16 penuh hingga 32K & FP8 128K pada 1× B200 | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Scout (17B×16E MoE)** | **82.22** | **121.45** | **139.45** | 231.40 | 235.90 | Muat FP8 128K dengan ruang cadangan ~52 GB pada 1× B200 | [llama-4-scout](https://cloudgpu.app/vram/llama-4-scout?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Large 123B (2411)** | **109.58** | **141.15** | **174.15** | 262.05 | 270.30 | Muat FP8 hingga 128K pada 1× B200 | [mistral-large-123b](https://cloudgpu.app/vram/mistral-large-123b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x22B (141B MoE)** | **103.03** | **156.05** | **177.05** | 298.85 | 304.10 | Muat FP8 hingga 128K pada 1× B200 | [mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | **147.88** | 253.62 | 271.25 | 495.97 | 500.38 | Muat INT4 hingga 128K pada 1× B200 (FP8 muat pada 2× B200) | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. Tautan Deployment & Kalkulator

- **Sewa B200 192GB:** [https://cloudgpu.app/id/rent-b200](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Kalkulator VRAM GPU Interaktif (6 bahasa):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Informasi Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
