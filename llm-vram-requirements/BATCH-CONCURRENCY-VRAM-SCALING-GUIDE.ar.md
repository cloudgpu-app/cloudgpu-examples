# دليل توسّع VRAM لنماذج LLM مفتوحة الأوزان مع تعدد المستخدمين وBatch Size (2026)

[← العودة إلى README العربي](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [دليل KV Cache / FP8 KV](./KV-CACHE-VRAM-GUIDE.ar.md) | [حلول OOM](./VRAM-OOM-TROUBLESHOOTING-GUIDE.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). مع ارتفاع عدد الطلبات المتزامنة، تبقى أوزان النموذج ثابتة بينما **تنمو ذاكرة KV cache بشكل خطي** وفق `التزامن × طول السياق`. الانتقال من مستخدم واحد إلى **4 مستخدمين متزامنين (concurrency = 4)** عند سياق 32K يدفع معظم النماذج لتجاوز سعة بطاقة GPU واحدة ما لم يتم تفعيل **FP8 KV cache** (`--kv-cache-dtype fp8`).

جميع الأرقام أدناه مأخوذة مباشرة من **مجموعة بيانات المستخدم الفردي لـ 100 نموذج** (`open_llm_vram_dataset.csv`) و**مجموعة بيانات التزامن=4 لـ 1,200 صف مع FP16/FP8 KV** (`open_llm_vram_concurrency_fp8kv.csv`) باستخدام المعادلة القابلة لإعادة الإنتاج: `Total VRAM = Weights + (KV Cache × Concurrency) + 1.0 GB + 5% × Weights`.

---

## 1. مقارنة التزامن = 1 مقابل التزامن = 4 (أوزان FP8، سياق 32K)

| النموذج | إجمالي VRAM عند c=1 (GB) | c=4 مع FP16 KV (GB) | c=4 مع FP8 KV (GB) | الوفّر عبر FP8 KV | فئة GPU المتاحة (c=4 مع FP8 KV) | صفحة VRAM المخصصة |
|---|---|---|---|---|---|---|
| **Llama 3.1 8B** | 13.43 | 25.43 (KV: 16.0) | **17.43** (KV: 8.0) | **8.00 GB** | **1× 24GB ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | 21.54 | 36.54 (KV: 20.0) | **26.54** (KV: 10.0) | **10.00 GB** | **1× 32GB ([RTX 5090](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** | 45.27 | 91.77 (KV: 62.0) | **60.77** (KV: 31.0) | **31.00 GB** | **1× 80GB ([H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [A100](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | 43.44 | 67.44 (KV: 32.0) | **51.44** (KV: 16.0) | **16.00 GB** | **1× 80GB ([H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [A100](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** | 85.13 | 115.13 (KV: 40.0) | **95.13** (KV: 20.0) | **20.00 GB** | **1× 141GB ([H200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B** | 253.62 | 271.25 (KV: 23.5) | **259.50** (KV: 11.75) | **11.75 GB** | **2× 141GB ([H200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) / 2× 192GB ([B200](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MLA)** | 707.69 | 714.13 (KV: 8.58) | **709.84** (KV: 4.29) | **4.29 GB** | **8× 141GB ([H200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) / 4× 192GB ([B200](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. خلاصات معمارية أساسية للتزامن في بيئة الإنتاج

- **ذاكرة FP8 KV تقلّص ضغط التزامن إلى النصف:** في نماذج **Llama 3.1 8B** و**Qwen3-14B** و**Gemma 3 27B**، التحول من FP16 KV إلى FP8 KV عند `concurrency=4, 32K` يبقي كل نموذج داخل بطاقة واحدة بسعة **24 GB** أو **32 GB** أو **80 GB** دون الحاجة للترقية إلى فئة أعلى.
- **الفرق بين MLA وGQA عند سياق 128K (`concurrency=4`، أوزان FP8):** يعتمد **DeepSeek-R1** على معمارية MLA، مما يُبقي ذاكرة FP16 KV لـ 4 مستخدمين عند 128K عند **34.31 GB** فقط (`17.16 GB` مع FP8 KV). في المقابل، تحتاج النماذج الكثيفة المعتمدة على GQA مثل **Llama 3.3 70B** إلى **160.0 GB** لـ FP16 KV (`80.0 GB` مع FP8 KV) و**Gemma 3 27B** إلى **248.0 GB** لـ FP16 KV (`124.0 GB` مع FP8 KV) عند 4× 128K.

---

## 3. احسب التزامن المخصص وانشر مباشرة

- **حاسبة VRAM التفاعلية (6 لغات منها العربية):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تُدار هذه الوثيقة بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
