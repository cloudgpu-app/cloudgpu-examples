# دليل ملخص سعة السياق الأقصى لبطاقة GPU واحدة (24GB إلى 192GB VRAM، مقارنة FP16 مقابل FP8 KV Cache)

[← العودة إلى README العربي](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [ملخص توفير التكميم VRAM (العربية)](./LLM-QUANTIZATION-SAVINGS-SUMMARY-GUIDE.ar.md)

نحن **فريق CloudGPU** ([cloudgpu.app](https://cloudgpu.app/ar/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). يلخّص هذا المرجع المباشر عدد النماذج من بين **100 نموذج LLM مفتوح الأوزان** في مجموعة بياناتنا العامة التي يمكن تشغيلها بسياق **8K و32K و128K و256K** على **بطاقة GPU واحدة** عبر 6 فئات من ذاكرة VRAM (**24GB و32GB و48GB و80GB و141GB و192GB**)، مع مقارنة **FP16 KV cache** مقابل **FP8 KV cache** (`open_llm_vram_max_context_by_gpu.csv` و`open_llm_vram_max_context_summary.csv`).

- **البيانات المهيكلة:** [open_llm_vram_max_context_summary.csv](./open_llm_vram_max_context_summary.csv) | [open_llm_vram_max_context_summary.jsonl](./open_llm_vram_max_context_summary.jsonl)
- **حاسبة VRAM التفاعلية (6 لغات منها العربية):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار والتوفّر الفعلي (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة — راجع صفحتي الأسعار والنشر):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## إجابات مباشرة رئيسية (نظرة سريعة)

1. **بطاقة 24GB واحدة (RTX 3090 / RTX 4090) بدقة INT4/Q4:**
   - تستوعب **76 / 100 نموذج** عند سياق 8K، و**61 / 100** عند 32K (FP16 KV)، و**36 / 100** عند 128K (FP16 KV).
   - تفعيل **FP8 KV cache** يرفع سعة 128K على بطاقة 24GB واحدة من **36 → 56 نموذجًا (+20 نموذجًا)** وسعة 256K من **18 → 36 نموذجًا (الضعف 2×)**.
2. **بطاقة 32GB واحدة (RTX 5090) مقابل بطاقة 48GB (RTX 4090 48GB / L40S) بدقة INT4/Q4:**
   - **32GB:** تستوعب **77** نموذجًا عند 8K، و**76** عند 32K (FP16 KV)، و**45** عند 128K (**62** مع FP8 KV).
   - **48GB:** تستوعب **85** نموذجًا عند 8K، و**77** عند 32K (FP16 KV؛ و**85** مع FP8 KV)، و**61** عند 128K (**76** مع FP8 KV).
3. **بطاقات 80GB (A100/H100) و141GB (H200) و192GB (B200) الفردية:**
   - **80GB INT4/Q4:** تستوعب **90** نموذجًا عند 8K و**85** عند 128K (**88** مع FP8 KV).
   - **141GB INT4/Q4:** تستوعب **91** نموذجًا عند 8K و**90** عند 128K (**91** مع FP8 KV).
   - **192GB INT4/Q4:** تستوعب **92** نموذجًا عند 8K و**91** عند 128K؛ وحتى بدقة **FP16/BF16** تستوعب بطاقة 192GB واحدة **85** نموذجًا عند 8K و**82** عند 128K (**85** مع FP8 KV).

---

## ملخص السياق الأقصى لبطاقة GPU واحدة بدقة INT4 / Q4 (100 نموذج LLM مفتوح الأوزان)

| ذاكرة VRAM | أمثلة البطاقات | KV Cache | يلائم 8K | يلائم 32K | يلائم 128K | يلائم 256K | وسيط أقصى الرموز (للنماذج الملائمة) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **24 GB** | RTX 3090 / RTX 4090 | FP16 KV | 76 | 61 | 36 | 18 | 118,013 |
| **24 GB** | RTX 3090 / RTX 4090 | FP8 KV | 76 | 75 | 56 | 36 | 236,027 |
| **32 GB** | RTX 5090 | FP16 KV | 77 | 76 | 45 | 25 | 167,706 |
| **32 GB** | RTX 5090 | FP8 KV | 77 | 77 | 62 | 45 | 335,413 |
| **48 GB** | RTX 4090 48GB / L40S | FP16 KV | 85 | 77 | 61 | 43 | 265,355 |
| **48 GB** | RTX 4090 48GB / L40S | FP8 KV | 85 | 85 | 76 | 61 | 530,710 |
| **80 GB** | A100 80GB / H100 80GB | FP16 KV | 90 | 89 | 85 | 62 | 456,556 |
| **80 GB** | A100 80GB / H100 80GB | FP8 KV | 90 | 90 | 88 | 85 | 913,112 |
| **141 GB** | H200 141GB | FP16 KV | 91 | 91 | 90 | 88 | 874,840 |
| **141 GB** | H200 141GB | FP8 KV | 91 | 91 | 91 | 90 | 1,749,680 |
| **192 GB** | B200 192GB | FP16 KV | 92 | 91 | 91 | 90 | 1,204,944 |
| **192 GB** | B200 192GB | FP8 KV | 92 | 91 | 91 | 91 | 2,409,889 |

---

## سعة سياق 128K لبطاقة واحدة في FP8 / INT8 وFP16 / BF16 (FP16 KV → FP8 KV)

| ذاكرة VRAM | أوزان FP8 (يلائم 8K) | أوزان FP8 (يلائم 128K: FP16→FP8 KV) | أوزان FP16 (يلائم 8K) | أوزان FP16 (يلائم 128K: FP16→FP8 KV) |
| :--- | ---: | ---: | ---: | ---: |
| **24 GB** | 54 | 27 → 39 | 38 | 17 → 25 |
| **32 GB** | 59 | 39 → 50 | 42 | 26 → 34 |
| **48 GB** | 76 | 56 → 61 | 54 | 40 → 49 |
| **80 GB** | 83 | 75 → 77 | 75 | 60 → 62 |
| **141 GB** | 89 | 88 → 88 | 77 | 77 → 77 |
| **192 GB** | 90 | 90 → 90 | 85 | 82 → 85 |

---

## المعادلة والأدوات ذات الصلة

$$\text{Total VRAM} = \text{Weights} + \text{KV Cache} + 1.0\text{ GB} + 0.05 \times \text{Weights}$$

احسب طول السياق الأقصى الدقيق لأي نموذج وبطاقة GPU عبر [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)، وتحقق من أحدث الأسعار وتوفّر البطاقات عبر [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) و[https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4).

*تُدار هذه الوثيقة بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
