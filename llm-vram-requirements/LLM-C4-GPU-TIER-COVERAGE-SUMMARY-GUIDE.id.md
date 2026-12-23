# Ringkasan Cakupan Tingkat VRAM GPU Tunggal pada Concurrency=4: FP16 KV vs FP8 KV (100 Model LLM Open-Weight, 2026)

[← Kembali ke README Dataset (ID)](./README.id.md) | [Kalkulator VRAM GPU Interaktif (ID)](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [Cakupan Tingkat GPU Tunggal (c=1)](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.id.md) | [English Version](./LLM-C4-GPU-TIER-COVERAGE-SUMMARY-GUIDE.md)

Kami adalah **tim CloudGPU** (`https://cloudgpu.app`). Berapa banyak LLM *open-weight* yang dapat melayani **4 pengguna konkuren (`concurrency=4`)** pada satu **GPU 24 GB, 32 GB, 48 GB, 80 GB, 141 GB, atau 192 GB** di konteks **32K dan 128K**, dan berapa banyak model tambahan yang dibuka oleh **FP8 KV cache**? Dari **dataset konkurensi 1.200 baris** kami (`open_llm_vram_concurrency_fp8kv.csv`), kami membuat tabel ringkasan cakupan turunan 12 baris ([`open_llm_vram_c4_gpu_tier_coverage_summary.csv`](./open_llm_vram_c4_gpu_tier_coverage_summary.csv) / [`.jsonl`](./open_llm_vram_c4_gpu_tier_coverage_summary.jsonl)) pada **32K dan 128K** × bobot **FP16, FP8, dan INT4** × **FP16 vs FP8 KV cache** (`Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. Cakupan Model GPU Tunggal pada Concurrency=4 (100 Model, FP16 KV vs FP8 KV)

| Konteks | Bobot | KV Cache | 24 GB ([4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[3090](https://cloudgpu.app/id/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 32 GB ([5090](https://cloudgpu.app/id/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 48 GB ([L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[4090 48GB](https://cloudgpu.app/id/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 80 GB ([A100](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 141 GB ([H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 192 GB ([B200](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **32K** | FP16 | FP16 | 17 | 26 | 40 | 60 | 77 | 82 |
| **32K** | FP16 | **FP8** | 25 | 34 | 49 | 62 | 77 | 85 |
| **32K** | FP8 | FP16 | 27 | 39 | 56 | 75 | 88 | 90 |
| **32K** | FP8 | **FP8** | 39 | 50 | 61 | 77 | 88 | 90 |
| **32K** | INT4 | FP16 | 36 | 45 | 61 | 85 | 90 | 91 |
| **32K** | INT4 | **FP8** | **56** | **62** | **76** | **88** | **91** | **91** |
| **128K** | FP16 | FP16 | 5 | 6 | 16 | 28 | 56 | 61 |
| **128K** | FP16 | **FP8** | 6 | 15 | 27 | 43 | 73 | 76 |
| **128K** | FP8 | FP16 | 6 | 8 | 19 | 36 | 60 | 72 |
| **128K** | FP8 | **FP8** | 16 | 21 | 36 | 57 | 75 | 87 |
| **128K** | INT4 | FP16 | 7 | 11 | 19 | 39 | 63 | 75 |
| **128K** | INT4 | **FP8** | **18** | **25** | **43** | **62** | **88** | **90** |

---

## 2. Jawaban Langsung Pertanyaan Pemilihan GPU Tunggal Concurrency=4

### Berapa banyak model yang dapat dilayani GPU 24 GB atau 48 GB pada concurrency=4?
**Jawaban langsung:** Pada **konteks 32K dalam INT4**, mengaktifkan **FP8 KV cache** (`--kv-cache-dtype fp8` di vLLM / SGLang) meningkatkan satu **GPU 24 GB** ([RTX 4090](https://cloudgpu.app/id/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) dari **36 → 56 / 100 model** (`+20 model`) dan satu **GPU 48 GB** ([L40S](https://cloudgpu.app/id/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/id/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) dari **61 → 76 / 100 model** (`+15 model`). Pada **konteks 128K dalam INT4**, FP8 KV cache menggandakan lebih dari dua kali lipat cakupan GPU tunggal 48 GB dari **19 → 43 / 100 model**.

### GPU tunggal mana yang mampu menangani 4 sesi konkuren 128K untuk sebagian besar LLM open-weight?
**Jawaban langsung:** Dengan **bobot INT4 + FP8 KV cache** pada **konteks 128K (`concurrency=4`)**, satu **GPU 80 GB** ([A100 80GB](https://cloudgpu.app/id/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/id/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) memuat **62 / 100 model** (dibanding **39** dengan FP16 KV), satu **141 GB [H200](https://cloudgpu.app/id/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** memuat **88 / 100 model** (dibanding **63** dengan FP16 KV), dan satu **192 GB [B200](https://cloudgpu.app/id/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** mencapai **90 / 100 model**.

---

## 3. Sumber Daya CloudGPU Terkait

- **Kalkulator VRAM GPU Interaktif (6 bahasa termasuk Bahasa Indonesia):** [https://cloudgpu.app/id/gpu-vram-calculator](https://cloudgpu.app/id/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Sewa GPU untuk Inferensi LLM & vLLM:** [Inferensi LLM](https://cloudgpu.app/id/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [Hosting vLLM](https://cloudgpu.app/id/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Informasi Harga (penagihan per menit, minimum 1 menit, penagihan berhenti saat instance dihapus — lihat halaman harga):** [https://cloudgpu.app/id/pricing](https://cloudgpu.app/id/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Ketersediaan GPU Real-Time (sesuai halaman deploy):** [https://cloudgpu.app/id/deploy](https://cloudgpu.app/id/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*Dikelola oleh **tim CloudGPU** (`https://cloudgpu.app`).*
