# دليل VRAM لنماذج LLM الصغيرة (1B–14B) عالية التزامن لبطاقات 24 GB و32 GB (2026)

[← العودة إلى README (العربية)](./README.ar.md) | [English](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.md) | [简体中文](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.zh.md) | [日本語](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.ja.md) | [Bahasa Indonesia](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.id.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache / FP8 KV (العربية)](./KV-CACHE-VRAM-GUIDE.ar.md) | [اختيار GPU فردي (العربية)](./GPU-TIER-SELECTION-GUIDE.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). تتميز نماذج LLM الصغيرة مفتوحة الأوزان (1B–14B معامل) بحجم أوزان صغير جداً (0.5–7.4 GB بدقة INT4)، مما يجعل من السهل التقليل من تقدير متطلبات VRAM عند **خدمة السياق الطويل المتزامن**. عند **سياق 32K–128K مع 4 مستخدمين متزامنين**، يمكن أن تتجاوز ذاكرة KV cache حجم أوزان النموذج بمقدار **5× إلى 30×**.

جميع الأرقام أدناه مأخوذة مباشرة من **مجموعة بيانات 100 نموذج مفتوح الأوزان** (`open_llm_vram_concurrency_fp8kv.csv`)، ومحسوبة بنفس المعادلات الدقيقة المستخدمة في [حاسبة VRAM لبطاقات GPU من CloudGPU](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`Total VRAM = Weights + KV Cache + 1 GB + 5% Weights`).

---

## 1. 10 نماذج صغيرة (1B–14B) عند Concurrency = 4 (أوزان INT4، مقارنة FP16 مقابل FP8 KV)

| النموذج الصغير | المعاملات | أوزان INT4 (GB) | إجمالي 32K FP16 KV | إجمالي 32K FP8 KV | إجمالي 128K FP16 KV | إجمالي 128K FP8 KV | صفحة VRAM المخصصة |
|---|---:|---:|---:|---:|---:|---:|---|
| **Qwen3-14B** | 14.8B | 7.40 | 28.77 GB | **18.77 GB** | 88.77 GB | 48.77 GB | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Phi-4 Reasoning (14B)** | 14.66B | 7.33 | 33.70 GB | **21.20 GB** | 108.70 GB | 58.70 GB | [/vram/phi-4-reasoning](https://cloudgpu.app/vram/phi-4-reasoning) |
| **Gemma 3 12B** | 12.2B | 6.10 | 55.41 GB | 31.41 GB | 199.41 GB | 103.41 GB | [/vram/gemma-3-12b](https://cloudgpu.app/vram/gemma-3-12b) |
| **Qwen3-8B** | 8.2B | 4.10 | **23.30 GB** | **14.30 GB** | 77.30 GB | 41.30 GB | [/vram/qwen3-8b](https://cloudgpu.app/vram/qwen3-8b) |
| **Llama 3.1 8B Instruct** | 8.03B | 4.01 | **21.22 GB** | **13.22 GB** | 69.22 GB | 37.22 GB | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen 2.5 7B Instruct** | 7.6B | 3.80 | **11.99 GB** | **8.49 GB** | 32.99 GB | **18.99 GB** | [/vram/qwen2-5-7b](https://cloudgpu.app/vram/qwen2-5-7b) |
| **Gemma 3 4B** | 4.3B | 2.15 | **20.26 GB** | **11.76 GB** | 71.26 GB | 37.26 GB | [/vram/gemma-3-4b](https://cloudgpu.app/vram/gemma-3-4b) |
| **Qwen3-4B** | 4.0B | 2.00 | **21.10 GB** | **12.10 GB** | 75.10 GB | 39.10 GB | [/vram/qwen3-4b](https://cloudgpu.app/vram/qwen3-4b) |
| **Llama 3.2 3B Instruct** | 3.21B | 1.60 | **16.69 GB** | **9.69 GB** | 58.69 GB | 30.69 GB | [/vram/llama-3-2-3b](https://cloudgpu.app/vram/llama-3-2-3b) |
| **Gemma 3 1B Instruct** | 1.0B | 0.50 | **4.78 GB** | **3.15 GB** | **14.53 GB** | **8.03 GB** | [/vram/gemma-3-1b](https://cloudgpu.app/vram/gemma-3-1b) |

*القيم بالخط العريض تعمل على بطاقة **24 GB** واحدة ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/ar/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)).*

---

## 2. إجابات مباشرة على الأسئلة الشائعة حول تزامن النماذج الصغيرة

### هل تستطيع بطاقة 24 GB واحدة (RTX 4090) خدمة 4 مستخدمين متزامنين على Qwen3-14B أو Phi-4 Reasoning بسياق 32K؟
**إجابة مباشرة:** نعم — عند تفعيل **FP8 KV cache** (`--kv-cache-dtype fp8` في vLLM / SGLang) مع **أوزان INT4**:
- **Qwen3-14B (32K، concurrency = 4):** ينخفض من **28.77 GB** (FP16 KV) إلى **18.77 GB** (FP8 KV)، مما يجعله يعمل بسلاسة على بطاقة **24 GB [RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)** واحدة.
- **Phi-4 Reasoning 14B (32K، concurrency = 4):** ينخفض من **33.70 GB** (FP16 KV) إلى **21.20 GB** (FP8 KV)، ويعمل على بطاقة **24 GB** واحدة.

### أي نموذج 7B–8B يتحمل سياق 128K مع 4 مستخدمين متزامنين على بطاقة 24 GB واحدة؟
**إجابة مباشرة:** يتطلب **Qwen 2.5 7B Instruct** (أوزان INT4 + FP8 KV) ذاكرة قدرها **18.99 GB** فقط لـ **4 جلسات متزامنة بطول 128K** — ويعمل على بطاقة **24 GB** واحدة. في المقابل، يحتاج **Llama 3.1 8B** (**37.22 GB**) و**Qwen3-8B** (**41.30 GB**) إلى بطاقة **48 GB** ([L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)) لنفس حمل العمل حتى مع FP8 KV.

### لماذا يحتاج Gemma 3 12B إلى VRAM أكثر من Qwen3-14B عند التزامن العالي؟
**إجابة مباشرة:** رغم أن **Gemma 3 12B** يمتلك أوزان INT4 أصغر (**6.10 GB** مقابل **7.40 GB** لـ Qwen3-14B)، فإن تخطيط انتباه GQA لديه يستخدم رؤوس/طبقات KV أكثر لكل رمز. عند **سياق 32K وconcurrency = 4**، يحتاج Gemma 3 12B إلى **55.41 GB** مع FP16 KV (أو **31.41 GB** مع FP8 KV، مما يعمل على **32 GB [RTX 5090](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)**)، مقارنة بـ **28.77 GB** / **18.77 GB** لـ Qwen3-14B.

---

## 3. موارد CloudGPU ذات الصلة

- **حاسبة VRAM التفاعلية (6 لغات):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **تأجير GPU للاستدلال وvLLM:** [استدلال LLM](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [استضافة vLLM](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [تأجير GPU (العربية)](https://cloudgpu.app/ar/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، حد أدنى دقيقة واحدة، تتوقف الفوترة فور حذف المثيل):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفر GPU المباشر:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تتم صيانته بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
