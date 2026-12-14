# دليل متطلبات VRAM لنماذج LLM مفتوحة الأوزان على بطاقة L40S (48GB) لعام 2026

[← العودة إلى README العربي](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [بطاقات 24GB مقابل 32GB](./CONSUMER-GPU-24GB-32GB-LLM-GUIDE.ar.md) | [H100 مقابل H200 مقابل B200](./DATACENTER-GPU-H100-H200-B200-GUIDE.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). تسد بطاقة واحدة بسعة **48 GB ([L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4))** الفجوة بين بطاقات المستهلك بسعة 24–32 GB وبطاقات مراكز البيانات بسعة 80 GB، حيث تشغّل **85/100** من النماذج مفتوحة الأوزان عند سياق 8K بدقة INT4، و**75/100** عند سياق 32K بدقة FP8 على بطاقة واحدة.

جميع الأرقام أدناه مأخوذة مباشرة من **مجموعة البيانات المفتوحة لـ 100 نموذج** (`open_llm_vram_dataset.csv`) و**ملخص توافق فئات GPU** (`open_llm_vram_gpu_fit_summary.csv`، عند concurrency = 1) باستخدام المعادلة القابلة لإعادة الإنتاج: `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`.

---

## 1. تغطية الـ 100 نموذج على بطاقة واحدة 48GB (L40S)

| الدقة (Precision) | سياق 8K | سياق 32K | سياق 128K |
|---|---|---|---|
| **INT4 / AWQ / Q4 (4-bit)** | **85 / 100** | **77 / 100** | **61 / 100** |
| **FP8 / INT8 (8-bit)** | **76 / 100** | **75 / 100** | 56 / 100 |
| **FP16 / BF16 (16-bit)** | 54 / 100 | 52 / 100 | 40 / 100 |

---

## 2. نماذج 27B–72B عالية القيمة على 1× 48GB (L40S)

| النموذج | الدقة | سياق 8K (GB) | سياق 32K (GB) | التوافق على 1× L40S (48GB) | صفحة VRAM المخصصة |
|---|---|---|---|---|---|
| **Gemma 3 27B** | FP8 / INT8 | **33.64** | **45.27** | **نعم (8K و32K)** | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | FP8 / INT8 | **37.44** | **43.44** | **نعم (8K و32K)** | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-32B** | FP8 / INT8 | **37.44** | **43.44** | **نعم (8K و32K)** | [deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** | INT4 / Q4 | **40.56** | 48.06 (يتطلب FP8 KV) | **نعم (8K؛ و32K مع FP8 KV)** | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B** | INT4 / Q4 | **41.67** | 49.17 (يتطلب FP8 KV) | **نعم (8K؛ و32K مع FP8 KV)** | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

- **نصيحة لنماذج 70B بدقة INT4 عند سياق 32K على 48GB:** تفعيل `--kv-cache-dtype fp8` في vLLM يقلل ذاكرة KV cache عند 32K إلى النصف، مما يُبقي كلاً من **Llama 3.3 70B INT4** و**Qwen2.5-72B INT4** بأريحية تحت حد 48 GB.

---

## 3. نشر L40S أو فحص أحمال العمل المخصصة

- **حاسبة VRAM التفاعلية (6 لغات منها العربية):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **استئجار L40S (48GB):** [https://cloudgpu.app/ar/rent-l40s](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تُدار هذه الوثيقة بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
