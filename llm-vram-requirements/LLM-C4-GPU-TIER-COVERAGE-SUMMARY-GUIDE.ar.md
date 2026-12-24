# ملخص تغطية فئات VRAM للبطاقة الفردية عند التزامن=4: FP16 KV مقابل FP8 KV (100 نموذج LLM مفتوح الأوزان، 2026)

[← العودة إلى README العربي](./README.ar.md) | [حاسبة VRAM التفاعلية (العربية)](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [تغطية فئات البطاقة الفردية (c=1)](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.ar.md) | [English Version](./LLM-C4-GPU-TIER-COVERAGE-SUMMARY-GUIDE.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). كم عدد نماذج LLM مفتوحة الأوزان التي يمكنها خدمة **4 مستخدمين متزامنين (`concurrency=4`)** على بطاقة GPU فردية سعة **24 GB أو 32 GB أو 48 GB أو 80 GB أو 141 GB أو 192 GB** عند طول سياق **32K و128K**، وكم نموذجًا إضافيًا يتيحه **FP8 KV cache**؟ من **مجموعة بيانات التزامن (1,200 صف)** (`open_llm_vram_concurrency_fp8kv.csv`)، أنشأنا جدول ملخص تغطية مشتق من 12 صفًا ([`open_llm_vram_c4_gpu_tier_coverage_summary.csv`](./open_llm_vram_c4_gpu_tier_coverage_summary.csv) / [`.jsonl`](./open_llm_vram_c4_gpu_tier_coverage_summary.jsonl)) عبر **32K و128K** × أوزان **FP16 وFP8 وINT4** × **FP16 مقابل FP8 KV cache** (`Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. تغطية النماذج للبطاقة الفردية عند التزامن=4 (100 نموذج، FP16 KV مقابل FP8 KV)

| السياق | الأوزان | KV Cache | 24 GB ([4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[3090](https://cloudgpu.app/ar/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 32 GB ([5090](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 48 GB ([L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[4090 48GB](https://cloudgpu.app/ar/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 80 GB ([A100](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 141 GB ([H200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 192 GB ([B200](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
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

## 2. إجابات مباشرة لأسئلة اختيار البطاقة الفردية عند التزامن=4

### كم عدد النماذج التي يمكن لبطاقة 24 GB أو 48 GB خدمتها عند التزامن=4؟
**إجابة مباشرة:** عند **سياق 32K بدقة INT4**، يرفع تفعيل **FP8 KV cache** (`--kv-cache-dtype fp8` في vLLM / SGLang) تغطية **بطاقة 24 GB فردية** ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) من **36 → 56 / 100 نموذجًا** (`+20 نموذجًا`) و**بطاقة 48 GB فردية** ([L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/ar/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) من **61 → 76 / 100 نموذجًا** (`+15 نموذجًا`). وعند **سياق 128K بدقة INT4**، يضاعف FP8 KV cache تغطية البطاقة الفردية 48 GB بأكثر من الضعف من **19 → 43 / 100 نموذجًا**.

### أي بطاقة GPU فردية تدعم 4 جلسات متزامنة بسياق 128K لمعظم النماذج مفتوحة الأوزان؟
**إجابة مباشرة:** مع **أوزان INT4 + FP8 KV cache** عند **سياق 128K (`concurrency=4`)**، تلائم **بطاقة 80 GB فردية** ([A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) عدد **62 / 100 نموذجًا** (مقابل **39** مع FP16 KV)، وتلائم **بطاقة 141 GB [H200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** عدد **88 / 100 نموذجًا** (مقابل **63** مع FP16 KV)، وتصل **بطاقة 192 GB [B200](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** إلى **90 / 100 نموذجًا**.

---

## 3. موارد CloudGPU ذات الصلة

- **حاسبة VRAM التفاعلية (6 لغات منها العربية):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **استئجار GPU لاستدلال LLM وvLLM:** [استدلال LLM](https://cloudgpu.app/ar/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [استضافة vLLM](https://cloudgpu.app/ar/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **معلومات الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة — راجع صفحة الأسعار):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي (وفق صفحة النشر):** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تتم صيانته بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
