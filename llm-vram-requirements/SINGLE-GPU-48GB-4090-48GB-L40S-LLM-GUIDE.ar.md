# دليل LLM لبطاقة GPU فردية 48GB: RTX 4090 48GB مقابل L40S 48GB (تقدير VRAM لنماذج 32B FP8 و70B INT4، 2026)

[← العودة إلى README مجموعة البيانات](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [دليل بطاقة فردية 3090 مقابل 4090 مقابل 5090](./SINGLE-GPU-RTX-3090-4090-5090-LLM-GUIDE.ar.md) | [دليل بطاقة فردية 80GB A100 مقابل H100](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). تمثّل بطاقة **GPU فردية بسعة 48 GB** — سواء **RTX 4090 48GB** أو **L40S 48GB** — الفئة الابتدائية للبطاقة الواحدة لتشغيل **نماذج 27B–32B بدقة FP8 وسياق 32K** (`36.02–45.27 GB`) و**نماذج 70B–72B بدقة INT4 وسياق 8K** (`40.56–41.67 GB`).

جميع الأرقام أدناه مأخوذة مباشرة من **مجموعة بيانات 100 نموذج LLM مفتوح الأوزان** الخاصة بنا (`open_llm_vram_dataset.csv`، مستخدم فردي، `إجمالي VRAM = الأوزان + ذاكرة KV Cache + 1.0 GB + 5% × الأوزان`).

---

## 1. كم نموذجاً من أصل 100 نموذج LLM مفتوح الأوزان يناسب بطاقة 1× 48GB GPU؟

| الدقة | سياق 8K (≤ 48 GB) | سياق 32K (≤ 48 GB) | سياق 128K (≤ 48 GB) | الفرق مقارنةً بـ 1× 32GB RTX 5090 (8K / 32K) |
|---|---|---|---|---|
| **INT4 / AWQ / GPTQ (4-bit)** | **85 / 100** | **77 / 100** | **61 / 100** | +8 نماذج / +1 نموذج |
| **FP8 / INT8 (8-bit)** | **76 / 100** | **75 / 100** | **56 / 100** | **+17 نموذجاً / +17 نموذجاً** |
| **FP16 / BF16 (16-bit)** | **54 / 100** | **52 / 100** | **40 / 100** | +12 نموذجاً / +14 نموذجاً |

---

## 2. نماذج 27B–72B البارزة المتاحة على بطاقة 1× 48GB GPU

| النموذج | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | ملخص الملاءمة على بطاقة 48GB فردية | صفحة VRAM المخصّصة |
|---|---|---|---|---|---|---|
| **Gemma 3 27B IT** | **19.26** | **30.88** | **33.64** | **45.27** | يعمل بدقة **FP8 حتى 32K** على 1× 48GB | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-30B-A3B (MoE)** | **17.76** | **20.01** | **33.77** | **36.02** | يعمل بدقة **FP8 حتى 32K** مع هامش ~12 GB | [qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | **20.22** | **26.22** | **37.44** | **43.44** | يعمل بدقة **FP8 حتى 32K** على 1× 48GB | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-32B** | **20.22** | **26.22** | **37.44** | **43.44** | يعمل بدقة **FP8 حتى 32K** على 1× 48GB | [deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B Instruct** | **40.56** | 48.06 | 77.63 | 85.13 | يعمل بدقة **INT4 8K** على 1× 48GB (يتطلب 32K بطاقة 80GB أو FP8 KV) | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B-Instruct** | **41.67** | 49.17 | 79.84 | 87.34 | يعمل بدقة **INT4 8K** على 1× 48GB (يتطلب 32K بطاقة 80GB أو FP8 KV) | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. روابط النشر والحاسبة

- **استئجار RTX 4090 48GB:** [https://cloudgpu.app/ar/rent-rtx-4090-48gb](https://cloudgpu.app/ar/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **استئجار L40S 48GB:** [https://cloudgpu.app/ar/rent-l40s](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **حاسبة VRAM التفاعلية (6 لغات):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تُدار هذه الوثيقة بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
