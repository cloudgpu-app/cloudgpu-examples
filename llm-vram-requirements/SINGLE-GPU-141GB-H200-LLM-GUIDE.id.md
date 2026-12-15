# Panduan LLM GPU Tunggal 141GB H200: Kapasitas VRAM 70B–235B & Konteks Panjang (2026)

[← Kembali ke README Dataset](./README.id.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Panduan GPU 80GB](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.id.md) | [H100 vs H200 vs B200](./DATACENTER-GPU-H100-H200-B200-GUIDE.id.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app/id/rent-gpu`). Satu unit **NVIDIA H200 141GB** menyediakan **141 GB HBM3e VRAM** dan **FP8 Tensor Cores** asli, sehingga tim dapat menjalankan **model 70B–72B dalam FP8 pada konteks 128K**, **model 109B–123B dalam FP8**, serta **Qwen3-235B-A22B dalam INT4** pada **1× GPU** tanpa overhead komunikasi tensor parallelism multi-GPU.

Seluruh angka di bawah ini diambil langsung dari **dataset 100 model open-weight** kami (`open_llm_vram_dataset.csv`, single-user, `Total VRAM = Bobot + KV Cache + 1.0 GB + 5% × Bobot`).

---

## 1. Berapa Banyak dari 100 LLM Open-Weight yang Muat di 1× 141GB H200?

| Presisi | Konteks 8K (≤ 141 GB) | Konteks 32K (≤ 141 GB) | Konteks 128K (≤ 141 GB) | Selisih vs 1× 80GB (128K) |
|---|---|---|---|---|
| **INT4 / AWQ / GPTQ (4-bit)** | **91 / 100** | **91 / 100** | **90 / 100** | +5 model |
| **FP8 / INT8 (8-bit)** | **89 / 100** | **88 / 100** | **88 / 100** | +13 model |
| **FP16 / BF16 (16-bit)** | **77 / 100** | **77 / 100** | **77 / 100** | +17 model |

---

## 2. Model Representatif 70B–235B yang Terbuka di 1× 141GB H200

| Model | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP8 128K (GB) | Ringkasan Kecocokan 1× 141GB H200 | Halaman VRAM Khusus |
|---|---|---|---|---|---|---|---|
| **Llama 3.3 70B Instruct** | **40.56** | **48.06** | **77.63** | **85.13** | **115.13** | Muat FP8 hingga 128K di 1× H200 | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B-Instruct** | **41.67** | **49.17** | **79.84** | **87.34** | **117.34** | Muat FP8 hingga 128K di 1× H200 | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Scout (17B×16E MoE)** | **59.73** | **64.22** | **116.95** | **121.45** | **139.45** | Muat FP8 hingga 128K (ketat) di 1× H200 | [llama-4-scout](https://cloudgpu.app/vram/llama-4-scout?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Large 123B (2411)** | **68.33** | **76.58** | **132.90** | 141.15 | 174.15 | Muat FP8 8K & INT4 32K di 1× H200 (FP8 32K muat di 1× 192GB B200) | [mistral-large-123b](https://cloudgpu.app/vram/mistral-large-123b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x22B (141B MoE)** | **76.78** | **82.03** | 150.80 | 156.05 | 177.05 | Muat INT4 8K & 32K di 1× H200 (FP8 muat di 1× 192GB B200) | [mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | **125.84** | **130.25** | 249.22 | 253.62 | 271.25 | Muat INT4 8K & 32K di 1× H200 (FP8 muat di 2× H200) | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. Tautan Deployment & Kalkulator

- **Sewa H200 141GB:** [https://cloudgpu.app/id/rent-h200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Kalkulator VRAM GPU Interaktif (6 bahasa):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Informasi Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app/id/rent-gpu`).*
