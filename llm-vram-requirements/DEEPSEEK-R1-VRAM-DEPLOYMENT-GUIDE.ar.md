# دليل متطلبات VRAM ونشر GPU لعائلة DeepSeek-R1 الكاملة (1.5B–671B، 2026)

[← العودة إلى README العربي](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [دليل نماذج الاستدلال VRAM](./REASONING-LLM-VRAM-GUIDE.ar.md) | [مقارنة النماذج الرئيسية](./FLAGSHIP-LLM-VRAM-COMPARISON.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). تغطي عائلة **DeepSeek-R1** أحجاماً تبدأ من **1.5B** حتى **671B MoE** (`DeepSeek-R1` و`DeepSeek-R1-0528`). نظراً لأن النسخة الرئيسية 671B تعتمد على **Multi-head Latent Attention (MLA)**، فإن سياق 32K يضيف نحو 1.6 GB فقط من ذاكرة KV cache مقارنة بسياق 8K، بينما تعتمد نسخ Distill الكثيفة (7B–70B) على GQA وتعمل على بطاقة GPU واحدة.

جميع الأرقام أدناه مأخوذة مباشرة من **مجموعة البيانات المفتوحة لـ 100 نموذج** (`open_llm_vram_dataset.csv`، للمستخدم الفردي، `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. مصفوفة VRAM لسلسلة DeepSeek-R1 وDistill (سياق 8K و32K)

| النموذج | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP16 8K (GB) | تكوين GPU الموصى به | صفحة VRAM المخصصة |
|---|---|---|---|---|---|---|---|
| **DeepSeek-R1-Distill-Qwen-1.5B** | **2.01** | **2.66** | 2.79 | 3.45 | 4.37 | 1× 24GB ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [deepseek-r1-distill-qwen-1-5b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-1-5b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-7B** | **5.43** | **6.74** | 9.42 | 10.73 | 17.40 | 1× 24GB ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [deepseek-r1-distill-qwen-7b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-7b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Llama-8B** | **6.20** | **9.20** | 10.40 | 13.40 | 18.80 | 1× 24GB ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [deepseek-r1-distill-llama-8b](https://cloudgpu.app/vram/deepseek-r1-distill-llama-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-14B** | **10.27** | **14.77** | 18.04 | 22.54 | 33.58 | 1× 24GB ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [deepseek-r1-distill-qwen-14b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-32B** | **20.22** | **26.22** | 37.44 | 43.44 | 71.88 | 1× 32GB ([RTX 5090](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)، INT4) / 1× 48GB ([L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)، FP8) | [deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Llama-70B** | **40.56** | **48.06** | 77.63 | 85.13 | 151.76 | 1× 48GB ([L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)، INT4 8K) / 1× 80GB ([H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)، FP8 8K) | [deepseek-r1-distill-llama-70b](https://cloudgpu.app/vram/deepseek-r1-distill-llama-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 / R1-0528 (671B MoE)** | **353.81** | **355.42** | **706.09** | **707.69** | 1410.64 | 8× 80GB ([H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)، INT4) / 8× 141GB ([H200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)، FP8) / 4× 192GB ([B200](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)، FP8) | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. روابط الحاسبة والنشر

- **حاسبة VRAM التفاعلية (6 لغات منها العربية):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تُدار هذه الوثيقة بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
