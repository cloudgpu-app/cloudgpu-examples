# ملخص توفير VRAM عبر تكميم نماذج LLM مفتوحة الأوزان (FP16 → FP8 وINT4 لـ 100 نموذج، 2026)

[← العودة إلى README العربي](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [دليل تكميم VRAM (العربية)](./QUANTIZATION-VRAM-GUIDE.ar.md) | [السياق الأقصى لكل GPU (العربية)](./MAX-CONTEXT-BY-GPU.ar.md)

نحن **فريق CloudGPU** ([cloudgpu.app](https://cloudgpu.app/ar/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). ما مقدار ذاكرة GPU (VRAM) الإجمالية التي يوفّرها تكميم الأوزان (*weight quantization*) فعليًا بعد احتساب **KV cache** و**حمل التشغيل (runtime overhead)**؟ انطلاقًا من **مجموعة بيانات 100 نموذج LLM مفتوح الأوزان** (`open_llm_vram_dataset.csv`)، أنشأنا جدولًا مشتقًا من 30 صفًا ([`open_llm_vram_quantization_savings_summary.csv`](./open_llm_vram_quantization_savings_summary.csv) / [`.jsonl`](./open_llm_vram_quantization_savings_summary.jsonl)) يقيس بدقة مقدار التوفير في إجمالي VRAM عند الانتقال من **FP16 → FP8 (8-bit)** ومن **FP16 → INT4 (4-bit)** عبر أطوال السياق **8K و32K و128K** (`إجمالي VRAM = الأوزان + KV Cache + 1.0 GB + 5% × الأوزان`، مستخدم واحد، FP16 KV cache).

---

## 1. ملخص توفير VRAM عبر التكميم لـ 100 نموذج (سياق 8K / 32K / 128K)

| السياق | الانتقال | وسيط VRAM في FP16 (GB) | وسيط VRAM الهدف (GB) | وسيط التوفير (GB) | متوسط التوفير (%) | يلائم 24 GB (FP16 → الهدف) | يلائم 48 GB (FP16 → الهدف) | يلائم 80 GB (FP16 → الهدف) |
|---|---|---:|---:|---:|---:|---|---|---|
| **8K** | **FP16 → FP8** | 34.66 | 18.20 | 16.49 | **45.16%** | 38 → **54** | 54 → **76** | 75 → **83** |
| **8K** | **FP16 → INT4** | 34.66 | 10.34 | 24.73 | **67.73%** | 38 → **76** | 54 → **85** | 75 → **90** |
| **32K** | **FP16 → FP8** | 38.37 | 24.61 | 16.49 | **40.81%** | 35 → **49** | 52 → **75** | 73 → **77** |
| **32K** | **FP16 → INT4** | 38.37 | 16.89 | 24.73 | **61.22%** | 35 → **61** | 52 → **77** | 73 → **89** |
| **128K** | **FP16 → FP8** | 64.56 | 45.02 | 16.49 | **31.53%** | 17 → **27** | 40 → **56** | 60 → **75** |
| **128K** | **FP16 → INT4** | 64.56 | 33.60 | 24.73 | **47.29%** | 17 → **36** | 40 → **61** | 60 → **85** |

---

## 2. توفير التكميم حسب فئة المعاملات (سياق 32K)

| فئة المعاملات | عدد النماذج | الانتقال | وسيط FP16 (GB) | وسيط الهدف (GB) | وسيط التوفير (GB) | متوسط التوفير (%) | يلائم 24 GB | يلائم 48 GB | يلائم 80 GB |
|---|---:|---|---:|---:|---:|---:|---|---|---|
| **صغيرة (1B–10B)** | 37 | FP16 → FP8 | 18.71 | 10.73 | 7.67 | 33.71% | 35 → 36 | 37 → 37 | 37 → 37 |
| **صغيرة (1B–10B)** | 37 | FP16 → INT4 | 18.71 | 7.02 | 11.50 | 50.57% | 35 → **37** | 37 → 37 | 37 → 37 |
| **متوسطة (11B–35B)** | 38 | FP16 → FP8 | 56.40 | 31.20 | 25.20 | 42.81% | 0 → 13 | 15 → **38** | 36 → 38 |
| **متوسطة (11B–35B)** | 38 | FP16 → INT4 | 56.40 | 19.01 | 37.80 | 64.22% | 0 → **24** | 15 → **38** | 36 → 38 |
| **كبيرة (36B–80B)** | 10 | FP16 → FP8 | 159.26 | 85.13 | 74.13 | 46.78% | 0 → 0 | 0 → 0 | 0 → 2 |
| **كبيرة (36B–80B)** | 10 | FP16 → INT4 | 159.26 | 48.06 | 111.20 | 70.17% | 0 → 0 | 0 → 2 | 0 → **10** |
| **فائقة (81B+)** | 15 | FP16 → FP8 | 847.00 | 427.00 | 420.00 | 49.27% | 0 → 0 | 0 → 0 | 0 → 0 |
| **فائقة (81B+)** | 15 | FP16 → INT4 | 847.00 | 217.00 | 630.00 | 73.90% | 0 → 0 | 0 → 0 | 0 → 4 |

---

## 3. إجابات مباشرة لأكثر أسئلة التكميم شيوعًا

### هل يقلّص تكميم INT4 إجمالي ذاكرة VRAM لنماذج LLM بنسبة 75% فعلًا؟
**الإجابة المباشرة:** ينطبق ذلك على أوزان النموذج فقط، وليس على إجمالي VRAM. عبر مجموعة البيانات المكوّنة من 100 نموذج، يقلّل الانتقال **FP16 → INT4** إجمالي VRAM بمتوسط **67.73%** عند سياق 8K، و**61.22%** عند سياق 32K، و**47.29%** عند سياق 128K—لأن ذاكرة FP16 KV cache وحمل التشغيل الثابت البالغ 1 GB لا ينكمشان عند تكميم الأوزان وحدها.

### أي فئة من أحجام النماذج تستفيد أكثر من FP8 أو INT4 على بطاقة GPU واحدة؟
**الإجابة المباشرة:** **النماذج المتوسطة 11B–35B** (38 نموذجًا). عند سياق 32K، لا يلائم أي نموذج (**0 من 38**) بطاقة 24 GB بدقة FP16، بينما يلائم **13 نموذجًا** في FP8 و**24 نموذجًا** في INT4؛ وعلى بطاقة 48 GB ([L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/ar/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4))، تعمل **جميع النماذج الـ 38** على بطاقة واحدة بعد التكميم إلى FP8 أو INT4. وبالمثل، تلائم **جميع النماذج الـ 10** في فئة **36B–80B** بطاقة **80 GB** واحدة ([A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) عند سياق 32K بدقة INT4 (مقابل **0 من 10** في FP16).

---

## 4. موارد CloudGPU ذات الصلة

- **حاسبة VRAM التفاعلية (6 لغات منها العربية):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **صفحات استئجار GPU:** [RTX 4090 (24 GB)](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S (48 GB)](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 80GB](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **معلومات الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة — راجع صفحة الأسعار):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي (وفق صفحة النشر):** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تُدار هذه الوثيقة بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
