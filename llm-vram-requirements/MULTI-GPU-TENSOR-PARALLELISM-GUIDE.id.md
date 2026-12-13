# Panduan Pembagian VRAM & Sizing Tensor Parallelism Multi-GPU (TP=2 / TP=4 / TP=8) (2026)

[← Kembali ke README Dataset (ID)](./README.id.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Panduan Multi-GPU (ID)](./MULTI-GPU-GUIDE.id.md) | [Solusi OOM (ID)](./VRAM-OOM-TROUBLESHOOTING-GUIDE.id.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Saat bobot model + KV cache + overhead runtime melebihi VRAM satu GPU, **Tensor Parallelism (TP)** membagi bobot model dan KV cache secara merata ke `2×`, `4×`, atau `8×` GPU sehingga setiap kartu menampung `1/TP` bobot dan KV cache ditambah overhead runtime lokal.

Seluruh angka di bawah ini berasal langsung dari **matriks sizing multi-GPU 300 baris** kami (`open_llm_vram_multi_gpu.csv`, konteks 32K, concurrency = 1) menggunakan rumus yang dapat direproduksi: `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`.

---

## 1. Model Unggulan: Matriks Jumlah GPU TP=2 / TP=4 / TP=8 (Konteks 32K)

| Model | Presisi | Total VRAM (GB) | RTX 4090 (24GB) | RTX 5090 (32GB) | L40S (48GB) | H100 (80GB) | H200 (141GB) | B200 (192GB) | Halaman VRAM Model |
|---|---|---|---|---|---|---|---|---|---|
| **Llama 3.3 70B Instruct** | FP16 / BF16 | **159.26** | 8× | 8× | 4× | 2× | 2× | 1× | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B Instruct** | FP8 / INT8 | **85.13** | 4× | 4× | 2× | 2× | 1× | 1× | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B Instruct** | INT4 / AWQ | **48.06** | 4× | 2× | 2× | 1× | 1× | 1× | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | FP16 / BF16 | **500.38** | >8 | >8 | >8 | 8× | 4× | 4× | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | FP8 / INT8 | **253.62** | >8 | 8× | 8× | 4× | 2× | 2× | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | INT4 / AWQ | **130.25** | 8× | 8× | 4× | 2× | 1× | 1× | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 405B Instruct** | FP16 / BF16 | **867.25** | >8 | >8 | >8 | >8 | 8× | 8× | [llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 405B Instruct** | FP8 / INT8 | **442.00** | >8 | >8 | >8 | 8× | 4× | 4× | [llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 405B Instruct** | INT4 / AWQ | **229.38** | >8 | 8× | 8× | 4× | 2× | 2× | [llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MoE)** | FP16 / BF16 | **1,412.24** | >8 | >8 | >8 | >8 | >8 | 8× | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MoE)** | FP8 / INT8 | **707.69** | >8 | >8 | >8 | >8 | 8× | 4× | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MoE)** | INT4 / AWQ | **355.42** | >8 | >8 | 8× | 8× | 4× | 2× | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. Aturan Praktis Tensor Parallelism

1. **Selalu pilih ukuran TP kelipatan pangkat dua (`2`, `4`, `8`)**: Jumlah *attention head* (dan *KV head* GQA) harus habis dibagi `tensor_parallel_size`. Sebagian besar model open-weight 70B–671B memiliki 8 KV head, sehingga `TP=2`, `TP=4`, dan `TP=8` terbagi rapi.
2. **Perhitungkan ruang konkurensi per GPU**: Membagi model `159.26 GB` ke `2× 80 GB` menyisakan ruang konkurensi yang sangat tipis; aktifkan `--kv-cache-dtype fp8` saat total penggunaan mendekati 90% VRAM gabungan.
3. **Contoh Perintah vLLM & SGLang**:
   ```bash
   # vLLM: Qwen3-235B-A22B FP8 pada 4x H100 80GB (TP=4)
   vllm serve Qwen/Qwen3-235B-A22B-FP8 \
     --tensor-parallel-size 4 \
     --max-model-len 32768 \
     --kv-cache-dtype fp8

   # SGLang: DeepSeek-R1 FP8 pada 8x H200 141GB (TP=8)
   python3 -m sglang.launch_server \
     --model-path deepseek-ai/DeepSeek-R1 \
     --tp 8 \
     --context-length 32768
   ```

---

## 3. Rencanakan Deploy Multi-GPU Anda

- **Kalkulator VRAM GPU Interaktif (6 bahasa termasuk Bahasa Indonesia):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pilihan Kelas Sewa GPU:** [RTX 4090 (24GB)](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090 (32GB)](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S (48GB)](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 (80GB)](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 (141GB)](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 (192GB)](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
