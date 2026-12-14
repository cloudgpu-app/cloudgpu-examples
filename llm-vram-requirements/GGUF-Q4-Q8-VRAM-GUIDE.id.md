# Panduan VRAM GGUF Q4 vs Q8 vs FP16 untuk Ollama & llama.cpp (2026)

[← Kembali ke README Bahasa Indonesia](./README.id.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Panduan Kuantisasi VRAM](./QUANTIZATION-VRAM-GUIDE.id.md) | [Pemilihan vLLM / Ollama / SGLang](./VLLM-OLLAMA-SGLANG-SIZING.id.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Di **Ollama** dan **llama.cpp**, **Q4** (GGUF 4-bit, misalnya `Q4_K_M`) memangkas VRAM bobot sekitar 75% dibanding FP16, sementara **Q8** (GGUF 8-bit, `Q8_0`) memangkas VRAM bobot sekitar 50% dengan kualitas mendekati FP16. Semua angka di bawah diambil langsung dari **dataset 100 model open-weight** kami (`open_llm_vram_dataset.csv`, single-user, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. Kebutuhan VRAM Q4 vs Q8 vs FP16 (Konteks 8K & 32K)

| Model | Q4 (4-bit) 8K (GB) | Q4 (4-bit) 32K (GB) | Q8 (8-bit) 8K (GB) | Q8 (8-bit) 32K (GB) | FP16 8K (GB) | Rekomendasi 1× GPU (Q4 / Q8) | Halaman VRAM Khusus |
|---|---|---|---|---|---|---|---|
| **Llama 3.1 8B** | **6.22** | **9.22** | 10.43 | 13.43 | 18.86 | 24GB ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-8B** | **6.43** | **9.80** | 10.73 | 14.11 | 19.34 | 24GB ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [qwen3-8b](https://cloudgpu.app/vram/qwen3-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | **10.02** | **13.77** | 17.79 | 21.54 | 33.33 | 24GB ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** | **19.26** | **30.88** | 33.64 | 45.27 | 62.41 | 24GB (Q4 8K) / 32GB (Q4 32K) / 48GB (Q8) | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | **20.22** | **26.22** | 37.44 | 43.44 | 71.88 | 24GB (Q4 8K) / 32GB (Q4 32K) / 48GB (Q8) | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** | **40.56** | **48.06** | 77.63 | 85.13 | 151.76 | 48GB ([L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4), Q4 8K) / 80GB ([H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4), Q8 8K) | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. Catatan Praktis Ukuran VRAM di Ollama & llama.cpp

- **Perhatikan `num_ctx` di Ollama:** Menaikkan konteks dari 8K ke 32K menambah **+11.62 GB** pada **Gemma 3 27B** (`19.26 → 30.88 GB` di Q4) dan **+6.00 GB** pada **Qwen3-32B** (`20.22 → 26.22 GB` di Q4), memindahkan keduanya dari 24GB ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) ke 32GB ([RTX 5090](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)).
- **Aktifkan kuantisasi KV cache saat mendekati batas:** Mengatur `OLLAMA_KV_CACHE_TYPE=q8_0` (atau `-ctk q8_0 -ctv q8_0` di `llama-server`) memangkas VRAM KV cache hingga separuhnya, menjaga **Llama 3.3 70B Q4 32K** tetap nyaman di bawah **48 GB ([L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4))**.

---

## 3. Cek Model Lain & Deploy

- **Kalkulator VRAM GPU Interaktif (6 bahasa termasuk Bahasa Indonesia):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
