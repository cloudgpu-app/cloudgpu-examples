# Panduan Ukuran VRAM & Troubleshooting OOM untuk vLLM, Ollama, dan SGLang (2026)

[← Kembali ke Kartu Dataset Bahasa Indonesia](./README.id.md) | [English Version](./VLLM-OLLAMA-SGLANG-SIZING.md) | [Kalkulator VRAM Interaktif (ID)](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

Kami adalah **tim CloudGPU** ([cloudgpu.app](https://cloudgpu.app/id/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). Seluruh angka VRAM acuan di bawah ini diambil langsung dari dataset terbuka `open_llm_vram_dataset.csv` dan `open_llm_vram_concurrency_fp8kv.csv`, menggunakan rumus yang sama dengan [Kalkulator VRAM CloudGPU](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4).

---

## 1. Perbedaan Alokasi VRAM: vLLM vs SGLang vs Ollama

| Mesin Inferensi | Perilaku Default VRAM | Flag Kontrol Memori Utama | Praktik Headroom Umum |
|---|---|---|---|
| **vLLM** | Memesan porsi tetap dari total VRAM untuk pool PagedAttention KV Cache saat startup (default `0.90`). | `--gpu-memory-utilization`, `--max-model-len`, `--max-num-seqs`, `--kv-cache-dtype fp8`, `--enforce-eager` | Turunkan `--gpu-memory-utilization` ke `0.85` jika terjadi CUDA graph OOM; batasi `--max-model-len`. |
| **SGLang** | Memesan porsi statis dari VRAM kosong untuk RadixAttention KV Cache (default `~0.88–0.90`). | `--mem-fraction-static`, `--context-length`, `--kv-cache-dtype fp8_e5m2`, `--disable-cuda-graph` | Turunkan `--mem-fraction-static` ke `0.80–0.85` untuk konteks panjang atau konkurensi tinggi. |
| **Ollama (llama.cpp)** | Mengalokasikan bobot + KV Cache dinamis berdasarkan `num_ctx` dan `OLLAMA_NUM_PARALLEL`. | `OLLAMA_MAX_LOADED_MODELS`, `OLLAMA_NUM_PARALLEL`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0` | Waspadai *silent CPU offloading* saat menaikkan `num_ctx` ke `32K`/`128K` di GPU 24 GB / 48 GB. |

---

## 2. Anggaran VRAM Acuan (Concurrency = 1, FP16 KV Cache)

| Model | Presisi | 8K Total (GB) | 32K Total (GB) | 128K Total (GB) | Halaman VRAM Model |
|---|---|---:|---:|---:|---|
| **Llama 3.1 8B** | FP16 / BF16 | **18.86** | **21.86** | **33.86** | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Llama 3.1 8B** | INT4 / Q4 | **6.22** | **9.22** | **21.22** | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen3-14B** | FP8 / INT8 | **17.79** | **21.54** | **36.54** | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Qwen3-14B** | INT4 / Q4 | **10.02** | **13.77** | **28.77** | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Qwen3-32B** | FP16 / BF16 | **71.88** | **77.88** | **101.88** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | FP8 / INT8 | **37.44** | **43.44** | **67.44** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | INT4 / Q4 | **20.22** | **26.22** | **50.22** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Llama 3.3 70B** | FP8 / INT8 | **77.63** | **85.13** | **115.13** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Llama 3.3 70B** | INT4 / Q4 | **40.56** | **48.06** | **78.06** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **DeepSeek-R1 (671B MoE)** | FP8 / INT8 | **706.09** | **707.69** | **714.13** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | INT4 / Q4 | **353.81** | **355.42** | **361.85** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |

---

## 3. Jawaban Langsung Skenario OOM Umum

### Mengapa vLLM langsung OOM di GPU 24 GB dengan Qwen3-32B INT4?
Pada **8K**, Qwen3-32B INT4 butuh **20,22 GB** (muat di 24 GB RTX 4090), tetapi tanpa `--max-model-len 8192`, vLLM memesan konteks bawaan 32K (**26,22 GB**) sehingga langsung OOM saat startup.

### Mengapa Llama 3.3 70B INT4 berjalan di L40S (48 GB) pada 8K tetapi gagal di 32K?
Pada **8K** butuh **40,56 GB**, sedangkan pada **32K** KV Cache naik menjadi 10,00 GB sehingga totalnya **48,06 GB** (melewati 48 GB). Solusinya: batasi `--max-model-len 16384`, aktifkan FP8 KV (`--kv-cache-dtype fp8`), atau naik ke GPU 80 GB (A100 80GB / H100).

### Mengapa Ollama melambat drastis saat `num_ctx` dinaikkan?
Ollama tidak langsung crash OOM melainkan memindahkan sebagian layer ke RAM/CPU. Aktifkan `OLLAMA_FLASH_ATTENTION=1` dan `OLLAMA_KV_CACHE_TYPE=q8_0`.

---

## 4. Deploy vLLM atau Ollama di CloudGPU

CloudGPU menggunakan **penagihan per menit (minimum 1 menit, penagihan berhenti saat instance dihapus)**. Lihat harga terbaru di [/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) dan ketersediaan GPU real-time di [/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4):
- [Template vLLM](https://cloudgpu.app/templates/vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [Template Ollama](https://cloudgpu.app/templates/ollama?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
