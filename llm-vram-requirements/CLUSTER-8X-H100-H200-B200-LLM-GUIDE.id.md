# Panduan Klaster LLM 8× H100 vs 8× H200 vs 8× B200: VRAM & Deployment Model Open-Weight 235B–1T (2026)

[← Kembali ke Dataset README](./README.id.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Panduan Multi-GPU (2×/4×/8×)](./MULTI-GPU-GUIDE.id.md) | [Panduan H100 vs H200 vs B200](./DATACENTER-GPU-H100-H200-B200-GUIDE.id.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Menjalankan LLM open-weight berukuran besar (235B–1T parameter) pada satu node 8-GPU bergantung pada total kapasitas HBM node: **8× H100 (640 GB)**, **8× H200 (1.128 GB)**, dan **8× B200 (1.536 GB)**.

Semua angka di bawah ini diambil langsung dari **dataset 100 model open-weight** kami (`open_llm_vram_dataset.csv`, single-user, `Total VRAM = Bobot + KV Cache + 1,0 GB + 5% × Bobot`).

---

## 1. Berapa Banyak dari 100 LLM Open-Weight yang Muat di Setiap Klaster 8× GPU?

| Kelas Klaster (Total VRAM) | INT4 / AWQ / GPTQ (8K / 32K / 128K) | FP8 / INT8 (8K / 32K / 128K) | FP16 / BF16 (8K / 32K / 128K) | Tonggak Kapasitas Utama |
|---|---|---|---|---|
| **8× H100 (640 GB)** | **100 / 100** | **95 / 100** | **91 / 100** | Muat seluruh 100 model di INT4 128K; FP8 hingga 480B & FP16 hingga 235B |
| **8× H200 (1.128 GB)** | **100 / 100** | **100 / 100** | **95 / 100** | Membuka **100/100 di FP8 128K** (termasuk 671B & 1T MoE) + 355B–480B di FP16 |
| **8× B200 (1.536 GB)** | **100 / 100** | **100 / 100** | **99 / 100** | Membuka **DeepSeek-R1/V3 671B dalam FP16/BF16 penuh pada 128K** di 1 node |

---

## 2. Matriks Sizing Model 235B–1T (8× H100 vs 8× H200 vs 8× B200)

| Model | INT4 128K (GB) | FP8 32K (GB) | FP8 128K (GB) | FP16 32K (GB) | FP16 128K (GB) | Node 8× Minimum (FP8 / FP16) | Halaman VRAM Khusus |
|---|---|---|---|---|---|---|---|
| **Qwen3-235B-A22B (MoE)** | **147.88** | **253.62** | **271.25** | **500.38** | **518.00** | 8× H100 / 8× H100 | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **GLM-4.5 (355B MoE)** | **233.38** | **385.25** | **419.75** | **758.00** | **792.50** | 8× H100 / 8× H200 | [glm-4-5](https://cloudgpu.app/vram/glm-4-5?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Maverick (17B×128E)** | **235.00** | **427.00** | **445.00** | **847.00** | **865.00** | 8× H100 / 8× H200 | [llama-4-maverick](https://cloudgpu.app/vram/llama-4-maverick?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 405B Instruct** | **276.62** | **442.00** | **489.25** | **867.25** | **914.50** | 8× H100 / 8× H200 | [llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-Coder-480B-A35B (MoE)** | **284.00** | **512.75** | **536.00** | **1,016.75** | **1,040.00** | 8× H100 / 8× H200 | [qwen3-coder-480b-a35b](https://cloudgpu.app/vram/qwen3-coder-480b-a35b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MoE)** | **361.85** | **707.69** | **714.13** | **1,412.24** | **1,418.68** | 8× H200 / 8× B200 | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-V3 (671B MoE)** | **361.85** | **707.69** | **714.13** | **1,412.24** | **1,418.68** | 8× H200 / 8× B200 | [deepseek-v3](https://cloudgpu.app/vram/deepseek-v3?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Kimi K2 (1T MoE)** | **534.58** | **1,053.14** | **1,059.58** | 2,103.14 | 2,109.58 | 8× H200 / Multi-node | [kimi-k2](https://cloudgpu.app/vram/kimi-k2?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. Aturan Pemilihan Cepat (Node Tunggal TP=8)

- **Pilih 8× H100 (640 GB)** untuk menjalankan **INT4/AWQ** pada model apa pun hingga 1T, **FP8** hingga 480B (Llama 3.1 405B, Llama 4 Maverick, Qwen3-Coder-480B-A35B), atau **FP16** hingga 235B (Qwen3-235B-A22B).
- **Pilih 8× H200 (1.128 GB)** untuk menjalankan **DeepSeek-R1/V3 (671B)** atau **Kimi K2 (1T)** dalam **FP8 native pada konteks 128K**, atau **Llama 3.1 405B / Llama 4 Maverick / Qwen3-Coder-480B-A35B** dalam **FP16/BF16 penuh**.
- **Pilih 8× B200 (1.536 GB)** untuk menjalankan **DeepSeek-R1/V3 (671B) dalam FP16/BF16 penuh pada konteks 128K** (1.418,68 GB) atau saat membutuhkan **lebih dari 470 GB ruang KV-cache** untuk konkurensi tinggi pada deployment **FP8 671B–1T**.

---

## 4. Tautan Deployment & Kalkulator

- **Sewa H100 80GB:** [https://cloudgpu.app/id/rent-h100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Sewa H200 141GB:** [https://cloudgpu.app/id/rent-h200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Sewa B200 192GB:** [https://cloudgpu.app/id/rent-b200](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Kalkulator VRAM GPU Interaktif (6 bahasa):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat dihancurkan):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Langsung:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
