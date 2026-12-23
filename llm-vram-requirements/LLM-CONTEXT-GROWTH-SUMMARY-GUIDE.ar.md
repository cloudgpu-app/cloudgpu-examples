# ملخص نمو ذاكرة VRAM لنماذج LLM مفتوحة الأوزان عبر أطوال السياق: 8K مقابل 32K مقابل 128K (100 نموذج، 2026)

[← العودة إلى README العربي](./README.ar.md) | [حاسبة VRAM التفاعلية (العربية)](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [توسّع KV Cache (GQA مقابل MLA)](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.ar.md) | [English Version](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). كم حجم ذاكرة GPU (VRAM) الإضافية الناتجة عن توسيع طول السياق من **8K (`8,192`) → 32K (`32,768`) → 128K (`131,072`)** رمزًا لنماذج LLM مفتوحة الأوزان، وكم عدد النماذج التي لم تعد تلائم بطاقة GPU فردية سعة 24 GB أو 48 GB أو 80 GB؟ من **مجموعة بيانات 100 نموذج مفتوح الأوزان** (`open_llm_vram_dataset.csv`)، أنشأنا جدول ملخص مشتق من 15 صفًا ([`open_llm_vram_context_growth_summary.csv`](./open_llm_vram_context_growth_summary.csv) / [`.jsonl`](./open_llm_vram_context_growth_summary.jsonl)) عبر **جميع النماذج المئة** و4 فئات لحجم المعلمات (`<=8B`، `9B-35B`، `36B-100B`، `>100B`) × **FP16 وFP8 وINT4** (`concurrency=1`، FP16 KV cache، `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. نمو VRAM من 8K → 32K → 128K (INT4 / Q4، تزامن = 1)

| فئة المعلمات | النماذج | وسيط 8K (GB) | وسيط 32K (GB) | وسيط 128K (GB) | وسيط +Δ 8K→32K | وسيط +Δ 8K→128K | يلائم 24 GB (8K→32K→128K) | يلائم 48 GB (8K→32K→128K) | يلائم 80 GB (8K→32K→128K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **جميع النماذج المئة** | 100 | **10.34** | **16.89** | **33.60** | +3.75 GB (+29.4%) | +18.75 GB (+147.0%) | **76 → 61 → 36** | **85 → 77 → 61** | **90 → 89 → 85** |
| **≤ 8B** | 28 | **4.12** | **6.72** | **15.34** | +2.53 GB (+48.8%) | +12.66 GB (+243.8%) | **28 → 28 → 25** | **28 → 28 → 26** | **28 → 28 → 28** |
| **9B – 35B** | 47 | **12.40** | **17.45** | **33.60** | +4.50 GB (+30.1%) | +22.50 GB (+150.7%) | **47 → 33 → 11** | **47 → 47 → 33** | **47 → 47 → 46** |
| **36B – 100B** | 10 | **40.56** | **48.06** | **78.06** | +7.50 GB (+18.2%) | +37.50 GB (+91.2%) | **1 → 0 → 0** | **10 → 2 → 2** | **10 → 10 → 9** |
| **> 100B** | 15 | **212.50** | **217.00** | **235.00** | +4.41 GB (+2.7%) | +22.04 GB (+13.4%) | 0 → 0 → 0 | 0 → 0 → 0 | **5 → 4 → 2** |

---

## 2. مقارنة الدقة عبر جميع النماذج المئة (8K → 32K → 128K)

| الدقة | وسيط 8K (GB) | وسيط 32K (GB) | وسيط 128K (GB) | وسيط النمو 8K→32K | وسيط النمو 8K→128K | يلائم 24 GB (8K→128K) | يلائم 48 GB (8K→128K) | يلائم 80 GB (8K→128K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **FP16 / BF16 (16-bit)** | 34.66 | 38.37 | 64.56 | +3.75 GB (+8.3%) | +18.75 GB (+41.7%) | 38 → 17 | 54 → 40 | 75 → 60 |
| **FP8 / INT8 (8-bit)** | 18.20 | 24.61 | 45.02 | +3.75 GB (+16.0%) | +18.75 GB (+80.1%) | 54 → 27 | 76 → 56 | 83 → 75 |
| **INT4 / AWQ / GPTQ / Q4** | 10.34 | 16.89 | 33.60 | +3.75 GB (+29.4%) | +18.75 GB (+147.0%) | **76 → 36** | **85 → 61** | **90 → 85** |

---

## 3. إجابات مباشرة لأسئلة توسّع طول السياق

### كم حجم VRAM الإضافية المطلوبة عند الانتقال من سياق 8K إلى 32K أو 128K؟
**إجابة مباشرة:** عبر جميع النماذج المئة مفتوحة الأوزان مع FP16 KV cache (تزامن=1)، تضيف زيادة السياق من **8K إلى 32K** وسيطًا قدره **+3.75 GB** (`+29.4%` في INT4، و`+16.0%` في FP8، و`+8.3%` في FP16)، بينما يضيف التوسّع من **8K إلى 128K** وسيطًا قدره **+18.75 GB** (`+147.0%` في INT4، و`+80.1%` في FP8، و`+41.7%` في FP16). وبما أن KV cache ينمو خطيًا مع طول السياق بغض النظر عن تكميم الأوزان، تشهد نماذج INT4 الأصغر أكبر قفزة نسبية في VRAM (بوسيط `+243.8%` لنماذج `≤8B` عند 128K).

### ما مدى تأثير سياق 128K على توافق البطاقة الفردية؟
**إجابة مباشرة:** في INT4 (تزامن=1)، تنخفض **بطاقة 24 GB فردية** ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/ar/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) من **76 / 100** نموذج عند 8K إلى **61** عند 32K و**36** عند 128K—بفقدان **40 نموذجًا** (معظمها في فئة `9B–35B` التي تنخفض من `47 → 11`). وتنخفض **بطاقة 48 GB فردية** ([L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/ar/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) من **85 → 61**، بينما تحتفظ **بطاقة 80 GB فردية** ([A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) بـ **85 / 100** نموذج حتى عند سياق 128K.

---

## 4. موارد CloudGPU ذات الصلة

- **حاسبة VRAM التفاعلية (6 لغات منها العربية):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **معلومات الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة — راجع صفحة الأسعار):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي (وفق صفحة النشر):** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تتم صيانته بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
