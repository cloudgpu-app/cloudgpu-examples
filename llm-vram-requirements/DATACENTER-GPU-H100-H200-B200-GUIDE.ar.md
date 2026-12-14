# دليل اختيار بطاقات GPU لمراكز البيانات: H100 (80GB) مقابل H200 (141GB) مقابل B200 (192GB) لنماذج LLM المفتوحة (2026)

[← العودة إلى README مجموعة البيانات (العربية)](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [التوازي التنسوري TP (العربية)](./MULTI-GPU-TENSOR-PARALLELISM-GUIDE.ar.md) | [مقارنة النماذج الرئيسية (العربية)](./FLAGSHIP-LLM-VRAM-COMPARISON.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). تقارن الفرق الهندسية التي تنشر نماذج LLM مفتوحة الأوزان بحجم 70B–671B سعة البطاقة الواحدة وتعدد البطاقات بين **80 GB ([H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4))** و**141 GB ([H200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4))** و**192 GB ([B200](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4))**.

جميع الأرقام أدناه مأخوذة مباشرة من **مجموعة بياناتنا لـ 100 نموذج LLM مفتوح الأوزان** (`open_llm_vram_dataset.csv`) و**ملخص توافق فئات GPU** (`open_llm_vram_gpu_fit_summary.csv`، concurrency = 1) وفق المعادلة القابلة لإعادة الإنتاج: `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`.

---

## 1. تغطية 100 نموذج على بطاقة GPU واحدة: 80GB مقابل 141GB مقابل 192GB

| فئة GPU | INT4 (8K / 32K / 128K) | FP8 / INT8 (8K / 32K / 128K) | FP16 / BF16 (8K / 32K / 128K) |
|---|---|---|---|
| **80 GB (A100 / H100)** | 90 / 89 / 85 | 83 / 77 / 75 | 75 / 73 / 60 |
| **141 GB (H200)** | 91 / 91 / 90 | 89 / 88 / 88 | 77 / 77 / 77 |
| **192 GB (B200)** | **92 / 91 / 91** | **90 / 90 / 90** | **85 / 85 / 82** |

---

## 2. ما تتيحه كل فئة على بطاقة GPU واحدة (دون الحاجة للتوازي التنسوري)

- **80 GB ([A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)):**
  - تشغيل **Llama 3.3 70B** بدقة **FP8 8K** (**77.63 GB**) أو **INT4 128K** (**78.06 GB**).
  - تشغيل **Gemma 3 27B** بدقة **FP16 32K** (**74.04 GB**) أو **INT4 128K** (**77.39 GB**).
- **141 GB ([H200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)):**
  - يتيح **+11 نموذجًا إضافيًا عند 32K FP8** (`77 → 88`) و**+17 نموذجًا عند 128K FP16** (`60 → 77`) مقارنةً بـ 80 GB.
  - تشغيل **Llama 3.3 70B FP8 عند 128K كامل** (**115.13 GB**) و**Qwen3-235B-A22B INT4 حتى 32K** (**130.25 GB**) على **بطاقة واحدة**.
- **192 GB ([B200](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)):**
  - يتيح **+22 نموذجًا إضافيًا عند 128K FP16** (`60 → 82`) مقارنةً بـ 80 GB.
  - تشغيل **Llama 3.3 70B FP16 عند 128K كامل** (**189.26 GB**) و**Qwen3-235B-A22B INT4 عند 128K كامل** (**147.88 GB**) على **بطاقة واحدة**.
  - يخفض عدد البطاقات إلى النصف لـ **DeepSeek-R1 671B**: بطاقتان **2× B200** لدقة INT4 (355.42 GB عند 32K) و**4× B200** لدقة FP8 (707.69 GB عند 32K).

---

## 3. خطّط لنشر GPU مراكز البيانات

- **حاسبة VRAM التفاعلية (6 لغات منها العربية):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **فئات بطاقات GPU لمراكز البيانات:** [A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 (80GB)](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 (141GB)](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 (192GB)](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تُدار وتُحدّث بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
