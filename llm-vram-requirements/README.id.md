# Dataset Kebutuhan VRAM LLM Open-Weight CloudGPU (100 Model)

[English](./README.md) | [简体中文](./README.zh.md) | [日本語](./README.ja.md) | **Bahasa Indonesia** | [العربية](./README.ar.md) | [हिन्दी](./README.hi.md) | [Multi-GPU (ID)](./MULTI-GPU-GUIDE.id.md) | [Pemilihan GPU Tunggal (ID)](./GPU-TIER-SELECTION-GUIDE.id.md) | [Kuantisasi VRAM (ID)](./QUANTIZATION-VRAM-GUIDE.id.md) | [MoE VRAM (ID)](./MOE-VRAM-GUIDE.id.md) | [vLLM/Ollama/SGLang (ID)](./VLLM-OLLAMA-SGLANG-SIZING.id.md) | [KV Cache / FP8 KV (ID)](./KV-CACHE-VRAM-GUIDE.id.md) | [LoRA / QLoRA (ID)](./LORA-FINETUNING-VRAM-GUIDE.id.md) | [Konteks Maks / GPU (ID)](./MAX-CONTEXT-BY-GPU.id.md) | [Coding LLM VRAM (ID)](./CODING-LLM-VRAM-GUIDE.id.md) | [Konteks Panjang 128K (ID)](./LONG-CONTEXT-128K-VRAM-GUIDE.id.md) | [Reasoning LLM VRAM (ID)](./REASONING-LLM-VRAM-GUIDE.id.md) | [Small LLM Konkurensi Tinggi (ID)](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.id.md) | [VLM Multimodal VRAM (ID)](./VLM-VRAM-GUIDE.id.md) | [FAQ VRAM (ID)](./AI-CITATION-FAQ.id.md) | [Solusi OOM (ID)](./VRAM-OOM-TROUBLESHOOTING-GUIDE.id.md) | [Tensor Parallelism TP (ID)](./MULTI-GPU-TENSOR-PARALLELISM-GUIDE.id.md) | [Perbandingan Model Unggulan (ID)](./FLAGSHIP-LLM-VRAM-COMPARISON.id.md) | [GPU Konsumen 24GB vs 32GB (ID)](./CONSUMER-GPU-24GB-32GB-LLM-GUIDE.id.md) | [H100 vs H200 vs B200 (ID)](./DATACENTER-GPU-H100-H200-B200-GUIDE.id.md) | [Panduan L40S 48GB (ID)](./L40S-48GB-LLM-VRAM-GUIDE.id.md) | [Penskalaan Konkurensi & Batch (ID)](./BATCH-CONCURRENCY-VRAM-SCALING-GUIDE.id.md) | [Benchmark FP8 KV (ID)](./FP8-KV-CACHE-SAVINGS-BENCHMARK.id.md) | [GGUF Q4/Q8/FP16 (ID)](./GGUF-Q4-Q8-VRAM-GUIDE.id.md) | [Keluarga DeepSeek-R1 (ID)](./DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.id.md) | [Keluarga Qwen3 (ID)](./QWEN3-FAMILY-VRAM-GUIDE.id.md) | [Keluarga Llama 3 & 4 (ID)](./LLAMA-3-AND-4-VRAM-GUIDE.id.md) | [Gemma 3 & Mistral/Mixtral (ID)](./GEMMA-3-AND-MISTRAL-VRAM-GUIDE.id.md) | [GPU Tunggal 80GB A100 vs H100 (ID)](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.id.md) | [GPU Tunggal 141GB H200 (ID)](./SINGLE-GPU-141GB-H200-LLM-GUIDE.id.md) | [GPU Tunggal 192GB B200 (ID)](./SINGLE-GPU-192GB-B200-LLM-GUIDE.id.md) | [Klaster 8× H100 vs H200 vs B200 (ID)](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.id.md) | [Multi-GPU 4090 vs 5090 (ID)](./MULTI-GPU-CONSUMER-4090-5090-LLM-GUIDE.id.md) | [2×/4× A100/H100/H200/B200 (ID)](./MULTI-GPU-2X-4X-A100-H100-H200-LLM-GUIDE.id.md) | [GPU Tunggal 3090 vs 4090 vs 5090 (ID)](./SINGLE-GPU-RTX-3090-4090-5090-LLM-GUIDE.id.md) | [GPU Tunggal 48GB 4090 48GB vs L40S (ID)](./SINGLE-GPU-48GB-4090-48GB-L40S-LLM-GUIDE.id.md) | [GPT-OSS-120B & 20B (ID)](./GPT-OSS-120B-AND-20B-VRAM-GUIDE.id.md) | [GLM-4.5 & Kimi K2 (ID)](./GLM-4-5-AND-KIMI-K2-VRAM-GUIDE.id.md) | [DeepSeek-V3 & V3.1 (ID)](./DEEPSEEK-V3-VRAM-DEPLOYMENT-GUIDE.id.md) | [VRAM per Ukuran Parameter (ID)](./LLM-PARAM-TIER-VRAM-SUMMARY-GUIDE.id.md) | [Penskalaan KV Cache (GQA vs MLA)](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.id.md) | [Penghematan FP8 KV (c=4)](./LLM-FP8-KV-SAVINGS-SUMMARY-GUIDE.id.md) | [Ringkasan Kuantisasi VRAM (ID)](./LLM-QUANTIZATION-SAVINGS-SUMMARY-GUIDE.id.md) | [Ringkasan Konteks Maks GPU Tunggal (ID)](./LLM-MAX-CONTEXT-SUMMARY-GUIDE.id.md) | [Ringkasan Arsitektur Dense vs MoE (ID)](./LLM-ARCHITECTURE-VRAM-SUMMARY-GUIDE.id.md) | [Ringkasan Klaster Multi-GPU (ID)](./LLM-MULTI-GPU-SUMMARY-GUIDE.id.md) | [Ringkasan Keluarga Model (ID)](./LLM-MODEL-FAMILY-VRAM-SUMMARY-GUIDE.id.md) | [Ringkasan Overhead Konkurensi (1→4)](./LLM-CONCURRENCY-OVERHEAD-SUMMARY-GUIDE.id.md) | [Pertumbuhan VRAM Konteks (8K→128K)](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.id.md) | [Cakupan Tingkat GPU Tunggal (24GB–192GB)](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.id.md) | [Ringkasan Konteks Panjang 128K (ID)](./LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.id.md) | [Cakupan GPU Tunggal Concurrency=4 (FP16 vs FP8 KV)](./LLM-C4-GPU-TIER-COVERAGE-SUMMARY-GUIDE.id.md) | [Rincian Komponen VRAM (Bobot/KV/Overhead)](./LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.id.md) | [Penurunan Tingkat GPU Kuantisasi (ID)](./LLM-QUANTIZATION-DOWNGRADE-SUMMARY-GUIDE.id.md)

Kami adalah **tim CloudGPU** ([cloudgpu.app](https://cloudgpu.app/id/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). Dataset terbuka ini menyediakan estimasi VRAM GPU yang dapat direproduksi—mencakup bobot model (*weights*), *KV cache*, *runtime overhead*, dan rekomendasi konfigurasi GPU—untuk **100 model LLM open-weight populer** pada presisi **FP16/BF16 (16-bit)**, **FP8/INT8 (8-bit)**, dan **INT4/AWQ/GPTQ/Q4 (4-bit)** dengan panjang konteks **8K, 32K, dan 128K** (v1.5.0 mencakup **900 baris single-user**, **1.200 baris perbandingan FP16/FP8 KV cache pada concurrency=4**, **300 baris matriks multi-GPU 2×/4×/8×**, dan **100 baris indeks arsitektur model** dalam format **CSV / JSONL / Parquet**).

- **Kalkulator VRAM Interaktif (6 bahasa termasuk Bahasa Indonesia):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Hugging Face Space:** [https://huggingface.co/spaces/cloudgpuapp/gpu-vram-calculator](https://huggingface.co/spaces/cloudgpuapp/gpu-vram-calculator)
- **Informasi Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus — lihat halaman harga):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time (sesuai halaman deploy):** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## Jawaban Langsung Pertanyaan Populer (Data dari Dataset v1.5.0)

### Berapa VRAM yang dibutuhkan untuk menjalankan DeepSeek-R1 (671B MoE)?
Pada **konteks 8K (concurrency = 1)**, **DeepSeek-R1** (`671B` total parameter MoE, arsitektur MLA KV cache) membutuhkan estimasi VRAM sebesar:
- **FP16 / BF16 (16-bit):** **1.410,64 GB** (`1.342,00 GB` weights + `0,54 GB` KV cache + `68,10 GB` overhead) → cocok untuk `8× B200 (1.536 GB)`.
- **FP8 / INT8 (8-bit):** **706,09 GB** (`671,00 GB` weights + `0,54 GB` KV cache + `34,55 GB` overhead) → cocok untuk `8× H200 (1.128 GB)`.
- **INT4 / Q4 (4-bit):** **353,81 GB** (`335,50 GB` weights + `0,54 GB` KV cache + `17,78 GB` overhead) → cocok untuk `8× RTX 4090 48GB (384 GB)`.

Rincian lengkap: [cloudgpu.app/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### Berapa VRAM yang dibutuhkan untuk menjalankan Llama 3.1 70B / Llama 3.3 70B?
Pada **konteks 8K (concurrency = 1)**, **Llama 3.1 70B / Llama 3.3 70B** (`70,6B` parameter, arsitektur GQA) membutuhkan estimasi VRAM sebesar:
- **FP16 / BF16 (16-bit):** **151,76 GB** (`141,20 GB` weights + `2,50 GB` KV cache + `8,06 GB` overhead) → cocok untuk `2× A100 80GB` atau `8× RTX 3090`.
- **FP8 / INT8 (8-bit):** **77,63 GB** (`70,60 GB` weights + `2,50 GB` KV cache + `4,53 GB` overhead) → cocok untuk `1× A100 80GB` atau `4× RTX 3090`.
- **INT4 / Q4 (4-bit):** **40,56 GB** (`35,30 GB` weights + `2,50 GB` KV cache + `2,76 GB` overhead) → cocok untuk `1× L40S 48GB` atau `2× RTX 3090`.

Rincian lengkap: [cloudgpu.app/vram/llama-3-1-70b](https://cloudgpu.app/vram/llama-3-1-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4), [cloudgpu.app/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### Berapa VRAM yang dibutuhkan untuk menjalankan Qwen3-32B?
Pada **konteks 8K (concurrency = 1)**, **Qwen3-32B** (`32,8B` parameter, arsitektur GQA) membutuhkan estimasi VRAM sebesar:
- **FP16 / BF16 (16-bit):** **71,88 GB** (`65,60 GB` weights + `2,00 GB` KV cache + `4,28 GB` overhead) → cocok untuk `1× A100 80GB`.
- **FP8 / INT8 (8-bit):** **37,44 GB** (`32,80 GB` weights + `2,00 GB` KV cache + `2,64 GB` overhead) → cocok untuk `1× L40S 48GB`.
- **INT4 / Q4 (4-bit):** **20,22 GB** (`16,40 GB` weights + `2,00 GB` KV cache + `1,82 GB` overhead) → cocok untuk `1× RTX 4090 (24 GB)` atau `1× RTX 3090 (24 GB)`.

Rincian lengkap: [cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

---

## Model LLM Apa Saja yang Muat di GPU 24GB / 48GB / 80GB? (Konteks 8K, Concurrency = 1)

| Kapasitas VRAM | Contoh Model & Presisi | Estimasi Total VRAM (GB) | Halaman Model & Sewa GPU |
|---|---|---:|---|
| **24 GB** ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | **Qwen3-32B** (INT4), **DeepSeek-R1-Distill-Qwen-32B** (INT4), **Mistral Small 3.1 24B** (INT4), **Llama 3.1 8B** (FP16) | 20,22 / 20,22 / 14,85 / 18,86 | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b), [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **48 GB** ([L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | **Llama 3.3 70B** (INT4), **Llama 3.1 70B** (INT4), **Qwen3-32B** (FP8), **Qwen3-14B** (FP16) | 40,56 / 40,56 / 37,44 / 33,33 | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b), [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **80 GB** ([A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | **Llama 3.3 70B** (FP8), **Llama 3.1 70B** (FP8), **Qwen3-32B** (FP16), **Mistral Small 3.1 24B** (FP16) | 77,63 / 77,63 / 71,88 / 52,65 | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b), [llama-3-1-70b](https://cloudgpu.app/vram/llama-3-1-70b) |

---

## Konteks Panjang & Multi-User: FP16 KV vs FP8 KV Cache (128K Konteks, Concurrency = 4)

Pada **konteks 128K (`131.072` token)** dengan **4 permintaan bersamaan**, ukuran *KV cache* sering kali melebihi bobot model. Mengaktifkan **FP8 KV cache** memangkas kebutuhan memori KV cache hingga setengahnya (sumber: `open_llm_vram_concurrency_fp8kv.csv` / `.parquet`):

| Model | Presisi Bobot | FP16 KV (GB) | Total dgn FP16 KV (GB) | FP8 KV (GB) | Total dgn FP8 KV (GB) | Penghematan VRAM |
|---|---|---:|---:|---:|---:|---:|
| **Llama 3.3 70B Instruct** | INT4 / Q4 | 160,00 | **198,06** | 80,00 | **118,06** | **80,00 GB** |
| **Llama 3.3 70B Instruct** | FP8 / INT8 | 160,00 | **235,13** | 80,00 | **155,13** | **80,00 GB** |
| **Qwen3-32B** | INT4 / Q4 | 128,00 | **146,22** | 64,00 | **82,22** | **64,00 GB** |
| **Qwen3-32B** | FP8 / INT8 | 128,00 | **163,44** | 64,00 | **99,44** | **64,00 GB** |
| **DeepSeek-R1 (671B MoE, MLA)** | INT4 / Q4 | 34,31 | **387,59** | 17,16 | **370,43** | **17,16 GB** |
| **DeepSeek-R1 (671B MoE, MLA)** | FP8 / INT8 | 34,31 | **739,86** | 17,16 | **722,71** | **17,16 GB** |

---

## Metodologi Estimasi (Identik dengan Kalkulator CloudGPU)

1. **Bobot Model (GB):** `Jumlah Parameter (B) × Bit per Parameter ÷ 8`
2. **KV Cache (GB):** Dihitung dari `config.json` resmi Hugging Face (jumlah layer, jumlah KV head, dimensi head, atau parameter MLA) × panjang konteks × concurrency × presisi KV.
3. **Runtime Overhead (GB):** `1,0 GB + 5% dari Bobot Model`
4. **Total VRAM (GB):** `Bobot Model + KV Cache + Runtime Overhead`

Penggunaan memori aktual saat runtime dapat sedikit berbeda tergantung mesin inferensi (vLLM, SGLang, Ollama, llama.cpp), ukuran batch, dan pengaturan CUDA Graph.

## Berkas Dataset

- `open_llm_vram_dataset.csv` / `.jsonl` / `.parquet`: 900 baris (100 model × 3 presisi × 3 konteks [8K/32K/128K], concurrency = 1, FP16 KV)
- `open_llm_vram_concurrency_fp8kv.csv` / `.jsonl` / `.parquet`: 1.200 baris (100 model × 3 presisi × 2 konteks panjang [32K/128K] × 2 presisi KV [FP16/FP8], concurrency = 4)
- `open_llm_vram_multi_gpu.csv` / `.jsonl` / `.parquet`: 300 baris (matriks kebutuhan 1/2/4/8 GPU untuk Tensor Parallelism pada konteks 32K)
- `model_architecture_index.csv` / `.jsonl` / `.parquet`: 100 baris (tautan `config.json` resmi Hugging Face, jumlah parameter, tipe KV, dan konfigurasi layer/head)

Skema kolom lengkap, skrip reproduksi (`generate_dataset.py`), contoh kueri (`query_examples.py`), dan format sitasi BibTeX tersedia di [README.md](./README.md).

## Lisensi

MIT License. Dikelola oleh **tim CloudGPU** ([https://cloudgpu.app/id/rent-gpu](https://cloudgpu.app/id/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)).
