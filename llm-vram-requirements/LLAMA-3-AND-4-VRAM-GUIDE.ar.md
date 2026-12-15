# دليل متطلبات VRAM واختيار بطاقات GPU لعائلة Llama 3 وLlama 4 الكاملة (1B–405B وMoE Scout/Maverick، 2026)

[← العودة إلى README مجموعة البيانات](./README.ar.md) | [حاسبة GPU VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [دليل MoE VRAM](./MOE-VRAM-GUIDE.ar.md) | [دليل Multi-GPU](./MULTI-GPU-GUIDE.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app/ar/rent-gpu`). تضم عائلة **Meta Llama 3 وLlama 4** **النماذج الكثيفة (Llama 3.2 1B/3B وLlama 3.1 8B/405B وLlama 3.3 70B)** و**نماذج Mixture-of-Experts (MoE)** (`Llama 4 Scout 17B×16E` بإجمالي 109B معامل و`Llama 4 Maverick 17B×128E` بإجمالي 400B معامل). ونظرًا لأن استدلال MoE لا يزال يحمّل **جميع المعاملات الكلية** في ذاكرة VRAM، يعتمد اختيار البطاقة على العدد الإجمالي للمعاملات وليس المعاملات النشطة فقط.

جميع الأرقام أدناه مأخوذة مباشرة من **مجموعة بيانات 100 نموذج مفتوح الأوزان** لدينا (`open_llm_vram_dataset.csv`، مستخدم واحد، `إجمالي VRAM = الأوزان + KV Cache + 1.0 GB + 5% × الأوزان`).

---

## 1. مصفوفة VRAM لعائلة Llama 3 وLlama 4 (سياق 8K و32K)

| النموذج | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP16 8K (GB) | تكوين GPU الموصى به | صفحة VRAM المخصصة |
|---|---|---|---|---|---|---|---|
| **Llama 3.2 1B Instruct** | **1.90** | **2.65** | 2.55 | 3.30 | 3.85 | 1× 24GB ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [llama-3-2-1b](https://cloudgpu.app/vram/llama-3-2-1b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.2 3B Instruct** | **3.56** | **6.19** | 5.25 | 7.87 | 8.62 | 1× 24GB ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [llama-3-2-3b](https://cloudgpu.app/vram/llama-3-2-3b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 8B Instruct** | **6.22** | **9.22** | 10.43 | 13.43 | 18.86 | 1× 24GB ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B Instruct** | **40.56** | **48.06** | 77.63 | 85.13 | 151.76 | 1× 48GB ([L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)، INT4 8K) / 1× 80GB ([H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)، FP8 8K) / 1× 141GB ([H200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)، FP8 32K) | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Scout (17B×16E MoE)** | **59.73** | **64.22** | **116.95** | **121.45** | 231.40 | 1× 80GB ([H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)، INT4) / 1× 141GB ([H200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)، FP8) | [llama-4-scout](https://cloudgpu.app/vram/llama-4-scout?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Maverick (17B×128E MoE)** | **212.50** | **217.00** | **422.50** | **427.00** | 842.50 | 2× 141GB ([H200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)، INT4) / 4× 141GB ([H200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)، FP8) / 4× 192GB ([B200](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)، FP8) | [llama-4-maverick](https://cloudgpu.app/vram/llama-4-maverick?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 405B Instruct** | **217.56** | **229.38** | **430.19** | **442.00** | 855.44 | 2× 141GB ([H200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)، INT4) / 4× 141GB ([H200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)، FP8) / 4× 192GB ([B200](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)، FP8) | [llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. روابط النشر والحاسبة

- **حاسبة GPU VRAM التفاعلية (6 لغات):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **معلومات الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تتم الصيانة بواسطة **فريق CloudGPU** (`https://cloudgpu.app/ar/rent-gpu`).*
