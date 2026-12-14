# معيار توفير VRAM بين FP8 وFP16 KV Cache (لـ 100 نموذج LLM مفتوح الأوزان، 2026)

[← العودة إلى README العربي](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [توسّع التزامن وBatch](./BATCH-CONCURRENCY-VRAM-SCALING-GUIDE.ar.md) | [دليل KV Cache / FP8 KV](./KV-CACHE-VRAM-GUIDE.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). يخفض تكميم ذاكرة KV cache من **FP16** إلى **FP8** (`--kv-cache-dtype fp8` في vLLM / SGLang) استهلاك ذاكرة KV cache بنسبة **50%** دون تعديل أوزان النموذج. عبر **مجموعة بيانات الـ 100 نموذج مفتوح الأوزان** عند **التزامن = 4 (concurrency = 4)**، يتيح تفعيل FP8 KV cache تشغيل ما يصل إلى **+21 نموذجاً إضافياً على بطاقة واحدة 80GB (سياق 128K بدقة FP8)** و**+20 نموذجاً إضافياً على بطاقة واحدة 24GB (سياق 32K بدقة INT4)**.

جميع الأرقام أدناه مأخوذة مباشرة من `open_llm_vram_concurrency_summary.csv` (36 صفاً: 6 فئات GPU × 3 دقات × طولَي سياق، محسوبة من `open_llm_vram_concurrency_fp8kv.csv`).

---

## 1. النماذج الإضافية المتاحة على 1× GPU عند تفعيل FP8 KV Cache (`concurrency = 4`)

| فئة البطاقة الواحدة | 32K INT4 (FP16 KV → FP8 KV) | 32K FP8 (FP16 KV → FP8 KV) | 128K FP8 (FP16 KV → FP8 KV) | استئجار GPU |
|---|---|---|---|---|
| **24 GB (RTX 4090)** | 36 → **56** (**+20**) | 27 → **39** (**+12**) | 6 → **16** (**+10**) | [rent-rtx-4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **32 GB (RTX 5090)** | 45 → **62** (**+17**) | 39 → **50** (**+11**) | 8 → **21** (**+13**) | [rent-rtx-5090](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **48 GB (L40S)** | 61 → **76** (**+15**) | 56 → **61** (**+5**) | 19 → **36** (**+17**) | [rent-l40s](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **80 GB (H100 / A100)** | 85 → **88** (**+3**) | 75 → **77** (**+2**) | 36 → **57** (**+21**) | [rent-h100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [rent-a100-80gb](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **141 GB (H200)** | 90 → **91** (**+1**) | 88 → **88** (+0) | 60 → **75** (**+15**) | [rent-h200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **192 GB (B200)** | 91 → **91** (+0) | 90 → **90** (+0) | 72 → **87** (**+15**) | [rent-b200](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. متى يحقق FP8 KV Cache الأثر الأكبر؟

- **بطاقات المستهلك 24–32 GB عند سياق 32K:** عند `concurrency=4, 32K INT4`، يضيف FP8 KV **+20 نموذجاً على 24 GB** و**+17 نموذجاً على 32 GB**، مما يحوّل إعدادات المستخدم الفردي إلى تشغيل 4 مستخدمين متزامنين على البطاقة نفسها.
- **بطاقات مراكز البيانات 80–192 GB عند سياق 128K:** عند `concurrency=4, 128K FP8`، تهيمن ذاكرة KV cache على إجمالي VRAM؛ ويفتح FP8 KV **+21 نموذجاً على 80 GB** و**+15 على 141 GB** و**+15 على 192 GB**.

---

## 3. تحقق من حمل العمل وانشر مباشرة

- **حاسبة VRAM التفاعلية (6 لغات منها العربية):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تُدار هذه الوثيقة بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
