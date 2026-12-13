# Panduan Troubleshooting CUDA Out-of-Memory (OOM) untuk Inferensi & Fine-Tuning LLM (2026)

[← Kembali ke README Dataset (ID)](./README.id.md) | [Kalkulator VRAM GPU Interaktif](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Panduan KV Cache & FP8 KV (ID)](./KV-CACHE-VRAM-GUIDE.id.md) | [Sizing vLLM / Ollama / SGLang (ID)](./VLLM-OLLAMA-SGLANG-SIZING.id.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Sebagian besar error `torch.cuda.OutOfMemoryError` atau `No available memory for the cache blocks` pada vLLM terjadi karena salah satu dari empat penyebab yang dapat diprediksi: **default panjang konteks terlalu tinggi**, **FP16 KV cache saat konkurensi**, **presisi bobot (*weight precision*) terlalu besar**, atau **belum mengaktifkan tensor parallelism multi-GPU**.

Seluruh angka VRAM di bawah ini berasal langsung dari **dataset 100 model LLM open-weight** kami (`open_llm_vram_dataset.csv`) dengan rumus yang dapat direproduksi: `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`.

---

## 1. Matriks Cepat: Gejala OOM → Akar Masalah → Solusi

| Error / Gejala | Penyebab Paling Umum | Perbaikan Flag / Konfigurasi Segera | Kapan Perlu Naik Kelas GPU |
|---|---|---|---|
| `CUDA out of memory` tepat saat memuat model | Bobot model + overhead runtime melebihi VRAM 1 GPU (misalnya, Llama 3.3 70B FP8 = **75.13 GB** dasar pada kartu 48 GB) | Turunkan dari FP16 → FP8/INT8 atau INT4/AWQ/GPTQ (`--quantization awq_marlin` / `fp8`) | Jika bobot INT4 + overhead tetap melebihi VRAM 1 kartu (misalnya, DeepSeek-R1 INT4 = **353.81 GB** → 8× 48GB / 8× 80GB) |
| vLLM `ValueError: The model's max seq len (131072) is larger than the maximum number of tokens that can be stored in KV cache` | Default `--max-model-len` mencoba mencadangkan KV cache 128K pada kartu 24 GB–48 GB | Batasi `--max-model-len 16384` atau `32768`, lalu aktifkan `--kv-cache-dtype fp8` | Jika beban kerja benar-benar membutuhkan konteks penuh 128K (misalnya, Gemma 3 27B INT4 128K = **77.39 GB** → [A100/H100 80 GB](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
| OOM hanya terjadi saat 3–4 pengguna mengirim prompt bersamaan | KV cache konkuren berlipat ganda secara linear mengikuti batch size (misalnya, Qwen3-14B INT4 pada 32K, concurrency=4 = **28.77 GB** FP16 KV) | Aktifkan `--kv-cache-dtype fp8` (menurunkan Qwen3-14B menjadi **18.77 GB**), turunkan `--max-num-seqs`, atau atur `--gpu-memory-utilization 0.90` | Saat FP8 KV + target konkurensi masih melebihi VRAM kartu → naik dari 24 GB ke [L40S 48 GB](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) atau [H100 80 GB](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| OOM saat fine-tuning QLoRA / LoRA | `micro_batch_size` terlalu besar, `seq_len` panjang, atau *gradient checkpointing* tidak aktif | Aktifkan `gradient_checkpointing=True`, `per_device_train_batch_size=1`, `optim="paged_adamw_8bit"`, dan FlashAttention-2 | QLoRA 70B–72B membutuhkan ~46–56 GB → [A100/H100 80 GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4); BF16 LoRA 70B membutuhkan multi-GPU |

---

## 2. Flag Engine yang Tepat untuk Menghentikan OOM Tanpa Ganti Hardware

### vLLM
```bash
vllm serve <model_id> \
  --max-model-len 32768 \
  --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 4
```
- **Alasan berhasil:** `--kv-cache-dtype fp8` memangkas VRAM KV cache sebesar **50%** (misalnya, Llama 3.3 70B pada 128K turun dari **78.06 GB** menjadi **58.06 GB**; Qwen3-14B pada 32K concurrency=4 turun dari **28.77 GB** menjadi **18.77 GB**).

### SGLang
```bash
python3 -m sglang.launch_server \
  --model-path <model_id> \
  --context-length 32768 \
  --kv-cache-dtype fp8_e5m2 \
  --mem-fraction-static 0.88
```

### Ollama
```bash
OLLAMA_FLASH_ATTENTION=1 \
OLLAMA_KV_CACHE_TYPE=q8_0 \
OLLAMA_NUM_PARALLEL=2 \
ollama serve
```
- **Alasan berhasil:** `OLLAMA_FLASH_ATTENTION=1` + `OLLAMA_KV_CACHE_TYPE=q8_0` memangkas memori KV cache hingga setengahnya dibanding FP16, sehingga mencegah *offloading* layer ke CPU secara diam-diam pada kartu 24 GB ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)).

---

## 3. Verifikasi Ruang VRAM Anda Sebelum Deploy

- **Kalkulator VRAM GPU Interaktif (6 bahasa termasuk Bahasa Indonesia):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Pilihan Kelas Sewa GPU:** [RTX 4090 (24GB)](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090 (32GB)](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S (48GB)](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 (80GB)](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 (141GB)](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 (192GB)](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time:** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
