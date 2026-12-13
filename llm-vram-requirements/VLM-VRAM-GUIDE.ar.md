# دليل VRAM لنماذج الرؤية واللغة (VLM): Qwen2.5-VL وInternVL3 وGemma 3 وLlama 4 وLLaVA (2026)

[← العودة إلى README (العربية)](./README.ar.md) | [English](./VLM-VRAM-GUIDE.md) | [简体中文](./VLM-VRAM-GUIDE.zh.md) | [日本語](./VLM-VRAM-GUIDE.ja.md) | [Bahasa Indonesia](./VLM-VRAM-GUIDE.id.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [اختيار GPU فردي (العربية)](./GPU-TIER-SELECTION-GUIDE.ar.md) | [KV Cache / FP8 KV (العربية)](./KV-CACHE-VRAM-GUIDE.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). تجمع نماذج الرؤية واللغة متعددة الوسائط (VLMs) بين عمود فقري لغوي ومشفّر رؤية. ونظراً لأن الصور عالية الدقة والمستندات متعددة الصفحات وإطارات الفيديو تتوسع إلى مئات أو آلاف الرموز البصرية، فإن **سياق 32K** غالباً ما يكون خط أساس أكثر واقعية لحساب VRAM من 8K لأحمال عمل VLM الإنتاجية.

جميع الأرقام أدناه مأخوذة مباشرة من **مجموعة بيانات 100 نموذج مفتوح الأوزان** (`open_llm_vram_dataset.csv`)، ومحسوبة بنفس المعادلات الدقيقة المستخدمة في [حاسبة VRAM لبطاقات GPU من CloudGPU](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`Total VRAM = Weights + KV Cache + 1 GB + 5% Weights`).

---

## 1. متطلبات VRAM لـ 12 نموذج VLM مفتوح الأوزان (سياق 8K و32K، Concurrency = 1)

| نموذج VLM | المعاملات | 8K INT4 (GB) | 8K INT8 (GB) | 8K FP16 (GB) | 32K INT4 (GB) | 32K INT8 (GB) | 32K FP16 (GB) | صفحة VRAM المخصصة |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Llama 4 Maverick (17B×128E)** | 400.0B | 212.50 | 422.50 | 842.50 | 217.00 | 427.00 | 847.00 | [/vram/llama-4-maverick](https://cloudgpu.app/vram/llama-4-maverick) |
| **Llama 4 Scout (17B×16E)** | 109.0B | 59.73 | 116.95 | 231.40 | 64.22 | 121.45 | 235.90 | [/vram/llama-4-scout](https://cloudgpu.app/vram/llama-4-scout) |
| **InternVL3 78B** | 78.0B | 44.45 | 85.40 | 167.30 | 51.95 | 92.90 | 174.80 | [/vram/internvl3-78b](https://cloudgpu.app/vram/internvl3-78b) |
| **Qwen2.5-VL 72B Instruct** | 73.4B | 42.04 | 80.57 | 157.64 | 49.54 | 88.07 | 165.14 | [/vram/qwen2-5-vl-72b](https://cloudgpu.app/vram/qwen2-5-vl-72b) |
| **LLaVA 1.6 34B** | 34.8B | 21.14 | 39.41 | 75.95 | 26.77 | 45.04 | 81.58 | [/vram/llava-1-6-34b](https://cloudgpu.app/vram/llava-1-6-34b) |
| **Qwen2.5-VL 32B Instruct** | 33.5B | 20.59 | 38.17 | 73.35 | 26.59 | 44.17 | 79.35 | [/vram/qwen2-5-vl-32b](https://cloudgpu.app/vram/qwen2-5-vl-32b) |
| **Gemma 3 27B IT** | 27.4B | 19.26 | 33.64 | 62.41 | 30.88 | 45.27 | 74.04 | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Pixtral 12B** | 12.4B | 8.76 | 15.27 | 28.29 | 12.51 | 19.02 | 32.04 | [/vram/pixtral-12b](https://cloudgpu.app/vram/pixtral-12b) |
| **Gemma 3 12B** | 12.2B | 10.40 | 16.81 | 29.62 | 19.41 | 25.81 | 38.62 | [/vram/gemma-3-12b](https://cloudgpu.app/vram/gemma-3-12b) |
| **Qwen2.5-VL 7B Instruct** | 8.3B | 5.79 | 10.15 | 18.87 | 7.11 | 11.46 | 20.18 | [/vram/qwen2-5-vl-7b](https://cloudgpu.app/vram/qwen2-5-vl-7b) |
| **InternVL3 8B** | 8.1B | 5.69 | 9.94 | 18.45 | 7.00 | 11.25 | 19.76 | [/vram/internvl3-8b](https://cloudgpu.app/vram/internvl3-8b) |
| **Gemma 3 4B** | 4.3B | 4.32 | 6.58 | 11.09 | 7.51 | 9.77 | 14.28 | [/vram/gemma-3-4b](https://cloudgpu.app/vram/gemma-3-4b) |

*ملاحظة: تضيف مخازن معالجة الصور وتنشيطات مشفر الرؤية هامشاً صغيراً فوق أوزان العمود الفقري اللغوي وKV cache. عند خدمة دفعات متعددة الصور أو OCR عالي الدقة على vLLM أو SGLang، اترك هامش VRAM لا يقل عن 10–15% أو احسب السعة لسياق 32K.*

---

## 2. إجابات مباشرة على الأسئلة الشائعة حول VRAM لنماذج VLM

### كم ذاكرة VRAM يحتاجها Qwen2.5-VL 72B أو InternVL3 78B؟
**إجابة مباشرة:**
- **Qwen2.5-VL 72B Instruct (73.4B):** يحتاج **42.04 GB** (8K) إلى **49.54 GB** (32K) بدقة **INT4**، و**80.57–88.07 GB** بدقة **INT8/FP8**، و**157.64–165.14 GB** بدقة **FP16**. للتشغيل على GPU واحد بسياق 32K، استخدم **بطاقة 80 GB** ([A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) لـ INT4، أو **141 GB [H200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** لـ INT8/FP8.
- **InternVL3 78B (78.0B):** يحتاج **44.45 GB** (8K) إلى **51.95 GB** (32K) بدقة **INT4**، و**85.40–92.90 GB** بدقة **INT8/FP8**، و**167.30–174.80 GB** بدقة **FP16**.

### ما هي نماذج VLM التي تعمل على بطاقة 24 GB (RTX 4090) مقابل بطاقة 32 GB / 48 GB؟
**إجابة مباشرة:**
- **24 GB ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** تشغّل **Qwen2.5-VL 7B** (20.18 GB) و**InternVL3 8B** (19.76 GB) بدقة **FP16 كاملة عند 32K**، و**Pixtral 12B** بدقة **INT8 عند 32K** (19.02 GB)، و**Qwen2.5-VL 32B** (20.59 GB) / **Gemma 3 27B IT** (19.26 GB) بدقة **INT4 عند 8K**.
- **32 GB ([RTX 5090](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** تتيح تشغيل **Qwen2.5-VL 32B** (26.59 GB) و**LLaVA 1.6 34B** (26.77 GB) و**Gemma 3 27B IT** (30.88 GB) بدقة **INT4 بسياق 32K كامل** على بطاقة واحدة.
- **48 GB ([L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** تشغّل **Qwen2.5-VL 32B** (44.17 GB) و**LLaVA 1.6 34B** (45.04 GB) و**Gemma 3 27B IT** (45.27 GB) بدقة **INT8/FP8 عند 32K**، أو **Qwen2.5-VL 72B** (42.04 GB) بدقة **INT4 عند 8K**.

### هل يمكن تشغيل Llama 4 Scout (109B) على بطاقة GPU واحدة؟
**إجابة مباشرة:** نعم. يتطلب **Llama 4 Scout (109B MoE)** ذاكرة قدرها **59.73 GB** (8K) إلى **64.22 GB** (32K) بدقة **INT4**، وهو ما يعمل على **بطاقة 80 GB واحدة** ([A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) أو [H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)). وعند **INT8/FP8** يتطلب **116.95–121.45 GB**، ويعمل على بطاقة **141 GB [H200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** واحدة.

---

## 3. موارد CloudGPU ذات الصلة

- **حاسبة VRAM التفاعلية (6 لغات):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **تأجير GPU للاستدلال:** [استدلال LLM](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [تأجير GPU (العربية)](https://cloudgpu.app/ar/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، حد أدنى دقيقة واحدة، تتوقف الفوترة فور حذف المثيل):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفر GPU المباشر:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تتم صيانته بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
