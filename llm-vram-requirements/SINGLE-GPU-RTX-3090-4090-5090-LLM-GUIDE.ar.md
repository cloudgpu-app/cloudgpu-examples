# دليل البطاقة الفردية RTX 3090 (24GB) مقابل RTX 4090 (24GB) مقابل RTX 5090 (32GB) لنماذج LLM: تحجيم 8B–32B (2026)

[← العودة إلى README مجموعة البيانات](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [دليل Multi-GPU 4090 مقابل 5090](./MULTI-GPU-CONSUMER-4090-5090-LLM-GUIDE.ar.md) | [مصفوفة توافق البطاقة الفردية CSV](./open_llm_vram_single_gpu_fit_matrix.csv)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). توفر كل من **RTX 3090** و**RTX 4090** سعة **24 GB VRAM**، بينما ترتقي **RTX 5090** إلى **32 GB VRAM**—وهي زيادة قدرها **8 GB** تفتح تشغيل **+15 نموذج LLM مفتوح الأوزان إضافياً عند سياق 32K بدقة INT4** (بما في ذلك **Qwen3-32B** و**DeepSeek-R1-Distill-Qwen-32B** و**Gemma 3 27B IT**).

جميع الأرقام أدناه مأخوذة مباشرة من **مجموعة بيانات 100 نموذج مفتوح الأوزان** (`open_llm_vram_dataset.csv`، مستخدم واحد، `إجمالي VRAM = الأوزان + KV Cache + 1.0 GB + 5% × الأوزان`).

---

## 1. كم نموذجاً من أصل 100 نموذج LLM مفتوح الأوزان يناسب بطاقة 24GB مقابل 32GB؟

| فئة البطاقة الفردية (VRAM) | INT4 / AWQ / GPTQ (8K / 32K / 128K) | FP8 / INT8 (8K / 32K / 128K) | FP16 / BF16 (8K / 32K / 128K) | أبرز ميزة للسعة |
|---|---|---|---|---|
| **1× RTX 3090 / RTX 4090 (24 GB)** | **76 / 61 / 36** | **54 / 49 / 27** | **38 / 35 / 17** | يشغّل 32B INT4 عند **8K** (`20.22 GB`) و14B FP8 عند **32K** (`21.54 GB`) |
| **1× RTX 5090 (32 GB)** | **77 / 76 / 45** | **59 / 58 / 39** | **42 / 38 / 26** | يفتح **32B و27B INT4 عند 32K** (`26.22–30.88 GB`، **+15 نموذجاً** مقارنة بـ 24 GB) |

---

## 2. مقارنة نماذج 8B–32B الشائعة على 24GB (3090/4090) مقابل 32GB (5090)

| النموذج | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP16 8K (GB) | ملخص التوافق للبطاقة الفردية | صفحة VRAM المخصصة |
|---|---|---|---|---|---|---|---|
| **Llama 3.1 8B Instruct** | **6.22** | **9.22** | **10.43** | **13.43** | **18.86** | يناسب FP16 8K وFP8 32K على 24 GB (3090/4090) | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | **10.02** | **13.77** | **17.79** | **21.54** | 33.33 | يناسب FP8 32K على 24 GB (3090/4090) | [qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-30B-A3B (MoE)** | **17.76** | **20.01** | 33.77 | 36.02 | 65.80 | يناسب INT4 32K على 24 GB (3090/4090) | [qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B IT** | **19.26** | **30.88** | 33.64 | 45.27 | 62.41 | 8K على 24 GB؛ **32K يتطلب 32 GB (RTX 5090)** | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | **20.22** | **26.22** | 37.44 | 43.44 | 71.88 | 8K على 24 GB؛ **32K يتطلب 32 GB (RTX 5090)** | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-32B** | **20.22** | **26.22** | 37.44 | 43.44 | 71.88 | 8K على 24 GB؛ **32K يتطلب 32 GB (RTX 5090)** | [deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. روابط النشر والحاسبة

- **استئجار RTX 3090 24GB:** [https://cloudgpu.app/ar/rent-rtx-3090](https://cloudgpu.app/ar/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **استئجار RTX 4090 24GB:** [https://cloudgpu.app/ar/rent-rtx-4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **استئجار RTX 5090 32GB:** [https://cloudgpu.app/ar/rent-rtx-5090](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **حاسبة GPU VRAM التفاعلية (6 لغات):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور الحذف):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توافر البطاقات المباشر:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تتم صيانته بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
