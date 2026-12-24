# ملخص تفصيل مكونات ذاكرة VRAM لنماذج LLM مفتوحة الأوزان: الأوزان مقابل KV Cache مقابل العبء التشغيلي (100 نموذج، 2026)

[← العودة إلى README العربي](./README.ar.md) | [حاسبة VRAM التفاعلية (العربية)](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [نمو VRAM عبر السياق (8K→128K)](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.ar.md) | [English Version](./LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). أين تذهب ذاكرة GPU (VRAM) فعليًا عند تشغيل نموذج LLM مفتوح الأوزان—**أوزان النموذج أم KV cache أم العبء التشغيلي (*runtime overhead*)**؟ اعتمادًا على **مجموعة بيانات 100 نموذج مفتوح الأوزان** (`open_llm_vram_dataset.csv`)، أنشأنا جدول تفصيل مكونات مشتق من 9 صفوف ([`open_llm_vram_component_breakdown_summary.csv`](./open_llm_vram_component_breakdown_summary.csv) / [`.jsonl`](./open_llm_vram_component_breakdown_summary.jsonl)) عبر أطوال السياق **8K و32K و128K** × أوزان **FP16 وFP8 وINT4** (`concurrency=1`، FP16 KV cache، `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. وسيط تفصيل مكونات VRAM عبر 100 نموذج LLM مفتوح الأوزان (تزامن = 1)

| السياق | الدقة | وسيط إجمالي VRAM (GB) | وسيط الأوزان (GB) | نسبة الأوزان (%) | وسيط KV Cache (GB) | نسبة KV (%) | وسيط العبء (GB) | نسبة العبء (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **8K** | **FP16** | 34.66 | 31.40 | **89.3%** | 1.25 | 2.8% | 2.57 | 7.4% |
| **8K** | **FP8** | 18.20 | 15.70 | **84.0%** | 1.25 | 5.3% | 1.79 | 9.6% |
| **8K** | **INT4** | 10.34 | 7.85 | **75.0%** | 1.25 | 9.8% | 1.39 | 12.9% |
| **32K** | **FP16** | 38.37 | 31.40 | **82.6%** | 5.00 | 10.3% | 2.57 | 6.2% |
| **32K** | **FP8** | 24.61 | 15.70 | **72.9%** | 5.00 | 18.4% | 1.79 | 7.1% |
| **32K** | **INT4** | 16.89 | 7.85 | **59.0%** | 5.00 | **30.3%** | 1.39 | 8.8% |
| **128K** | **FP16** | 64.56 | 31.40 | **64.2%** | 20.00 | **31.4%** | 2.57 | 4.8% |
| **128K** | **FP8** | 45.02 | 15.70 | **48.4%** | 20.00 | **47.4%** | 1.79 | 4.8% |
| **128K** | **INT4** | 33.60 | 7.85 | **32.5%** | 20.00 | **63.5%** | 1.39 | 4.8% |

---

## 2. إجابات مباشرة لأسئلة تكوين ذاكرة LLM

### ما النسبة المئوية من VRAM التي تستهلكها أوزان النموذج مقابل KV cache؟
**إجابة مباشرة:** عند **سياق 8K** (`concurrency=1`)، تهيمن **أوزان النموذج** على VRAM عبر جميع مستويات الدقة (وسيط **89.3%** في FP16، و**84.0%** في FP8، و**75.0%** في INT4)، بينما يبقى FP16 KV cache دون **10%** (`2.8%–9.8%`). وعند **سياق 128K**، ينعكس التوازن في النماذج المكمّمة: في **FP8** تتقاسم الأوزان (**48.4%**) وKV cache (**47.4%**) الذاكرة بالتساوي تقريبًا؛ وفي **INT4** يصبح **KV cache (63.5%)** قرابة ضعف **أوزان النموذج (32.5%)**.

### كم حجم العبء التشغيلي الذي يجب تخصيصه فوق الأوزان وKV cache؟
**إجابة مباشرة:** وفق معادلة حاسبة CloudGPU (`Overhead = 1.0 GB + 5% × Weights`)، يبلغ وسيط العبء التشغيلي **1.39 GB** في INT4، و**1.79 GB** في FP8، و**2.57 GB** في FP16—وهو يمثل **12.9%** من إجمالي VRAM لنماذج INT4 قصيرة السياق عند 8K، ويتناقص إلى **4.8%** عند سياق 128K مع نمو KV cache.

---

## 3. موارد CloudGPU ذات الصلة

- **حاسبة VRAM التفاعلية (6 لغات منها العربية):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **استئجار GPU لاستدلال LLM وvLLM:** [استدلال LLM](https://cloudgpu.app/ar/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [استضافة vLLM](https://cloudgpu.app/ar/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **معلومات الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة — راجع صفحة الأسعار):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي (وفق صفحة النشر):** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تتم صيانته بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
