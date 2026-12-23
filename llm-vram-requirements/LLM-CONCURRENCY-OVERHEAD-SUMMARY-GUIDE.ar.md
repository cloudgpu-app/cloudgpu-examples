# ملخص عبء التزامن لنماذج LLM: قفزة ذاكرة VRAM من 1 → 4 مستخدمين متزامنين (100 نموذج مفتوح الأوزان، 2026)

[← العودة إلى README العربي](./README.ar.md) | [حاسبة VRAM التفاعلية (العربية)](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [ملخص توفير FP8 KV (c=4)](./LLM-FP8-KV-SAVINGS-SUMMARY-GUIDE.ar.md) | [English Version](./LLM-CONCURRENCY-OVERHEAD-SUMMARY-GUIDE.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). كم حجم ذاكرة GPU (VRAM) الإضافية التي تحتاجها عند توسيع نموذج LLM مفتوح الأوزان من **مستخدم واحد إلى 4 مستخدمين متزامنين**؟ اعتمادًا على **مجموعة بيانات 100 نموذج مفتوح الأوزان** (`open_llm_vram_dataset.csv` و`open_llm_vram_concurrency_fp8kv.csv`)، أنشأنا جدول ملخص مشتق من 20 صفًا ([`open_llm_vram_concurrency_overhead_summary.csv`](./open_llm_vram_concurrency_overhead_summary.csv) / [`.jsonl`](./open_llm_vram_concurrency_overhead_summary.jsonl)) يقيس **قفزة VRAM عند التزامن 1 → 4** بأوزان INT4 لطولي السياق **32K و128K** مع **FP16 مقابل FP8 KV cache** (`Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. ملخص قفزة VRAM عند التزامن 1 → 4 لجميع النماذج المئة (أوزان INT4)

| طول السياق | دقة KV Cache | وسيط VRAM لـ c=1 (GB) | وسيط VRAM لـ c=4 (GB) | وسيط VRAM الإضافية (GB) | متوسط الزيادة (%) | يلائم 24 GB (c=1 → c=4) | يلائم 48 GB (c=1 → c=4) | يلائم 80 GB (c=1 → c=4) |
|---|---|---:|---:|---:|---:|---|---|---|
| **32K** | **FP16 KV** | 16.89 | 33.60 | **+15.00** | **+93.72%** | 61 → **36** | 77 → **61** | 89 → **85** |
| **32K** | **FP8 KV** | 16.89 | 23.01 | **+5.00** | **+31.24%** | 61 → **56** | 77 → **76** | 89 → **88** |
| **128K** | **FP16 KV** | 33.60 | 95.75 | **+60.00** | **+174.06%** | 36 → **7** | 61 → **19** | 85 → **39** |
| **128K** | **FP8 KV** | 33.60 | 55.86 | **+20.00** | **+58.02%** | 36 → **18** | 61 → **43** | 85 → **62** |

---

## 2. إجابات مباشرة لأسئلة توسّع التزامن

### كم حجم VRAM الإضافية المطلوبة لـ 4 مستخدمين متزامنين عند سياق 128K؟
**إجابة مباشرة:** عبر جميع النماذج المئة بأوزان INT4 مع **FP16 KV cache**، يؤدي التوسّع من جلسة واحدة إلى 4 جلسات متزامنة بسياق 128K إلى زيادة وسيطة قدرها **+60.00 GB** (بمتوسط زيادة **+174.06%** في إجمالي VRAM)، مما يخفض توافق **بطاقة GPU فردية سعة 80 GB** ([A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) من **85 نموذجًا إلى 39 نموذجًا**.

### ما مقدار تخفيف FP8 KV cache لعبء التزامن؟
**إجابة مباشرة:** يؤدي التبديل إلى **FP8 KV cache** (`--kv-cache-dtype fp8` في vLLM / SGLang) إلى تقليص وسيط عبء التزامن 1→4 عند 32K من **+15.00 GB** إلى **+5.00 GB** (مما يُبقي **56 من أصل 61 نموذجًا** على **بطاقة 24 GB فردية** مثل [RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4))، وعند 128K من **+60.00 GB** إلى **+20.00 GB** (مما يعيد توافق **48 GB [L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)** الفردية من **19 إلى 43 نموذجًا** وتوافق **80 GB** الفردية من **39 إلى 62 نموذجًا**).

---

## 3. موارد CloudGPU ذات الصلة

- **حاسبة VRAM التفاعلية (6 لغات منها العربية):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **استئجار GPU لاستدلال LLM وvLLM:** [استدلال LLM](https://cloudgpu.app/ar/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [استضافة vLLM](https://cloudgpu.app/ar/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **معلومات الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة — راجع صفحة الأسعار):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي (وفق صفحة النشر):** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تتم صيانته بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
