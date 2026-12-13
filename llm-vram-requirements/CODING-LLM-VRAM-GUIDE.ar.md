# دليل VRAM لنماذج البرمجة (Coding LLM): Qwen3-Coder وQwen2.5-Coder وDevstral وCodestral وDeepSeek-Coder (2026)

[← العودة إلى README (العربية)](./README.ar.md) | [English](./CODING-LLM-VRAM-GUIDE.md) | [简体中文](./CODING-LLM-VRAM-GUIDE.zh.md) | [日本語](./CODING-LLM-VRAM-GUIDE.ja.md) | [Bahasa Indonesia](./CODING-LLM-VRAM-GUIDE.id.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [اختيار GPU فردي (العربية)](./GPU-TIER-SELECTION-GUIDE.ar.md) | [KV Cache / FP8 KV (العربية)](./KV-CACHE-VRAM-GUIDE.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). تستهلك مساعدات البرمجة على مستوى المستودع وإعادة الهيكلة متعددة الملفات ووكلاء البرمجة (مثل مساعدات IDE ووكلاء CLI) بشكل روتيني **سياقاً يتراوح بين 32K و128K رمزاً**. غالباً ما يؤدي تقدير ذاكرة VRAM لسياق 8K فقط إلى أخطاء نفاد الذاكرة (OOM) بمجرد فهرسة قاعدة الشيفرة داخل الموجه.

جميع الأرقام أدناه مأخوذة مباشرة من **مجموعة بيانات 100 نموذج مفتوح الأوزان** (`open_llm_vram_dataset.csv`)، ومحسوبة بنفس المعادلات الدقيقة المستخدمة في [حاسبة VRAM لبطاقات GPU من CloudGPU](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`Total VRAM = Weights + KV Cache + 1 GB + 5% Weights`).

---

## 1. 10 نماذج برمجة مفتوحة الأوزان: متطلبات VRAM عند 8K / 32K / 128K (Concurrency = 1)

| نموذج البرمجة | المعاملات | 8K INT4 (GB) | 8K INT8 (GB) | 8K FP16 (GB) | 32K INT4 (GB) | 32K INT8 (GB) | 128K INT4 (GB) | صفحة VRAM المخصصة |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Qwen3-Coder-480B-A35B (MoE)** | 480.0B | 254.94 | 506.94 | 1010.94 | 260.75 | 512.75 | 284.00 | [/vram/qwen3-coder-480b-a35b](https://cloudgpu.app/vram/qwen3-coder-480b-a35b) |
| **CodeLlama 34B** | 33.7B | 20.19 | 37.89 | 73.27 | 24.69 | 42.39 | 42.69 | [/vram/codellama-34b](https://cloudgpu.app/vram/codellama-34b) |
| **Qwen2.5-Coder-32B-Instruct** | 32.8B | 20.22 | 37.44 | 71.88 | 26.22 | 43.44 | 50.22 | [/vram/qwen2-5-coder-32b](https://cloudgpu.app/vram/qwen2-5-coder-32b) |
| **Qwen3-Coder-30B-A3B (MoE)** | 30.5B | 17.76 | 33.77 | 65.80 | 20.01 | 36.02 | 29.01 | [/vram/qwen3-coder-30b-a3b](https://cloudgpu.app/vram/qwen3-coder-30b-a3b) |
| **Devstral Small 24B** | 24.0B | 14.85 | 27.45 | 52.65 | 18.60 | 31.20 | 33.60 | [/vram/devstral-small-24b](https://cloudgpu.app/vram/devstral-small-24b) |
| **Codestral 22B v0.1** | 22.2B | 14.40 | 26.06 | 49.37 | 19.66 | 31.31 | 40.66 | [/vram/codestral-22b](https://cloudgpu.app/vram/codestral-22b) |
| **StarCoder2 15B** | 15.95B | 10.00 | 18.37 | 35.12 | 11.87 | 20.25 | 19.37 | [/vram/starcoder2-15b](https://cloudgpu.app/vram/starcoder2-15b) |
| **DeepSeek Coder V2 Lite (16B MoE)** | 15.7B | 9.48 | 17.72 | 34.21 | 10.19 | 18.43 | 13.04 | [/vram/deepseek-coder-v2-lite](https://cloudgpu.app/vram/deepseek-coder-v2-lite) |
| **Qwen 2.5 Coder 14B Instruct** | 14.7B | 10.22 | 17.93 | 33.37 | 14.72 | 22.43 | 32.72 | [/vram/qwen2-5-coder-14b](https://cloudgpu.app/vram/qwen2-5-coder-14b) |
| **Qwen 2.5 Coder 7B Instruct** | 7.6B | 5.43 | 9.42 | 17.40 | 6.74 | 10.73 | 11.99 | [/vram/qwen2-5-coder-7b](https://cloudgpu.app/vram/qwen2-5-coder-7b) |

---

## 2. إجابات مباشرة على الأسئلة الشائعة حول VRAM لنماذج البرمجة

### كم ذاكرة VRAM يحتاجها Qwen2.5-Coder-32B وQwen3-Coder-30B-A3B لسياق برمجة 32K–128K؟
**إجابة مباشرة:**
- **Qwen3-Coder-30B-A3B (MoE):** يستهلك **20.01 GB** عند **32K INT4** (يعمل على بطاقة **24 GB [RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)** واحدة) و**29.01 GB** عند **128K INT4** (يعمل على بطاقة **32 GB [RTX 5090](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)** واحدة). عند **INT8/FP8 بسياق 32K** يتطلب **36.02 GB** (يعمل على بطاقة **48 GB [L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)** واحدة).
- **Qwen2.5-Coder-32B-Instruct:** يستهلك **20.22 GB** عند **8K INT4** (بطاقة 24 GB)، و**26.22 GB** عند **32K INT4** (RTX 5090 32 GB أو L40S 48 GB)، و**43.44 GB** عند **32K INT8** (L40S 48 GB)، و**50.22 GB** عند **128K INT4** (80 GB [A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)).

### ما هي نماذج البرمجة التي تعمل على بطاقة 24 GB واحدة بسياق 128K؟
**إجابة مباشرة:** ثلاثة نماذج برمجة في مجموعة بياناتنا المكونة من 100 نموذج تعمل على **بطاقة 24 GB واحدة** ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/ar/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) بسياق **128K كامل (INT4، concurrency = 1)**:
- **Qwen 2.5 Coder 7B Instruct:** **11.99 GB**
- **DeepSeek Coder V2 Lite (16B MoE, MLA):** **13.04 GB** (تضغط معمارية MLA ذاكرة KV لسياق 128K إلى ~3.5 GB فقط)
- **StarCoder2 15B:** **19.37 GB**

وبالنسبة لسياق **32K (INT4)** على بطاقة 24 GB، يمكنك أيضاً تشغيل **Devstral Small 24B** (**18.60 GB**) و**Codestral 22B** (**19.66 GB**) و**Qwen3-Coder-30B-A3B** (**20.01 GB**).

### ما هي تهيئة GPU المطلوبة لتشغيل Qwen3-Coder-480B-A35B (MoE)؟
**إجابة مباشرة:** يتطلب **Qwen3-Coder-480B-A35B** ذاكرة قدرها **254.94 GB** (8K) أو **260.75 GB** (32K) أو **284.00 GB** (128K) بدقة **INT4**. يعمل ذلك على **4× H100 (320 GB)** أو **2× B200 (384 GB)** أو **8× RTX 4090 48GB (384 GB)**. وعند **INT8/FP8** يتطلب **506.94–512.75 GB** (يعمل على **8× A100/H100 80GB** أو **4× H200**).

---

## 3. موارد CloudGPU ذات الصلة

- **حاسبة VRAM التفاعلية (6 لغات):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **تأجير GPU للاستدلال وvLLM:** [استدلال LLM](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [استضافة vLLM](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [تأجير GPU (العربية)](https://cloudgpu.app/ar/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، حد أدنى دقيقة واحدة، تتوقف الفوترة فور حذف المثيل):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفر GPU المباشر:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تتم صيانته بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
