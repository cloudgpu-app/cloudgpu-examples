# دليل تعدد البطاقات RTX 4090 (24GB/48GB) مقابل RTX 5090 (32GB) لنماذج LLM: تحجيم العناقيد من 48GB إلى 384GB (2026)

[← العودة إلى README مجموعة البيانات](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [دليل بطاقات المستهلكين 24GB مقابل 32GB](./CONSUMER-GPU-24GB-32GB-LLM-GUIDE.ar.md) | [دليل عنقود 8× H100 مقابل H200 مقابل B200](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). تغطي العقد متعددة البطاقات المبنية ببطاقات **RTX 4090 24GB** و**RTX 5090 32GB** و**RTX 4090 48GB** سعة تتراوح من **48 GB إلى 384 GB من إجمالي VRAM**، مما يشمل كل شيء من **70B بدقة INT4/FP8** وصولاً إلى **DeepSeek-R1/V3 671B بدقة INT4 وسياق 128K** (`361.85 GB` على **8× RTX 4090 48GB**).

جميع الأرقام أدناه مأخوذة مباشرة من **مجموعة بيانات 100 نموذج مفتوح الأوزان** (`open_llm_vram_dataset.csv`، مستخدم واحد، `إجمالي VRAM = الأوزان + KV Cache + 1.0 GB + 5% × الأوزان`).

---

## 1. كم نموذجاً من أصل 100 نموذج LLM مفتوح الأوزان يناسب كل فئة Multi-GPU 4090/5090؟

| تكوين Multi-GPU (إجمالي VRAM) | INT4 / AWQ / GPTQ (8K / 32K / 128K) | FP8 / INT8 (8K / 32K / 128K) | FP16 / BF16 (8K / 32K / 128K) | أبرز ميزة للسعة |
|---|---|---|---|---|
| **2× RTX 4090 24GB (48 GB)** | **85 / 77 / 61** | **76 / 75 / 56** | **54 / 52 / 40** | بوابة 70B INT4 8K (`40.56 GB`) و32B FP8 32K (`37.44 GB`) |
| **2× RTX 5090 32GB (64 GB)** | **88 / 86 / 74** | **77 / 77 / 62** | **61 / 59 / 50** | يشغّل 70B–72B INT4 حتى 32K (`48.06 GB`) مع هامش مريح |
| **4× RTX 4090 24GB / 2× RTX 4090 48GB (96 GB)** | **90 / 90 / 87** | **85 / 85 / 76** | **76 / 76 / 62** | يشغّل **70B–72B FP8 32K** (`85.13–87.34 GB`) و**32B FP16 32K** |
| **4× RTX 5090 32GB (128 GB)** | **91 / 90 / 90** | **88 / 88 / 85** | **77 / 77 / 76** | يشغّل **70B–72B FP8 128K** (`115.13–117.34 GB`) و**123B INT4 128K** |
| **8× RTX 4090 24GB / 4× RTX 4090 48GB (192 GB)** | **92 / 91 / 91** | **90 / 90 / 90** | **85 / 85 / 82** | يشغّل **70B–72B FP16 32K** و**123B–141B FP8 128K** و**235B INT4 128K** |
| **8× RTX 5090 32GB (256 GB)** | **95 / 94 / 93** | **91 / 91 / 90** | **88 / 88 / 88** | يشغّل **235B FP8 32K** (`253.62 GB`) و**355B–400B INT4 128K** |
| **8× RTX 4090 48GB (384 GB)** | **99 / 99 / 99** | **92 / 91 / 91** | **90 / 90 / 90** | يفتح **DeepSeek-R1/V3 671B INT4 128K** (`361.85 GB`) |

---

## 2. قواعد الاختيار السريع (بطاقات المستهلكين / محطات العمل المتعددة)

- **2× RTX 4090 24GB (48 GB) أو 2× RTX 5090 32GB (64 GB):** الأنسب لأحمال **70B–72B INT4** (8K–32K) و**32B FP8/INT8**.
- **4× RTX 4090 24GB / 2× RTX 4090 48GB (96 GB) أو 4× RTX 5090 32GB (128 GB):** يفتح **70B–72B FP8** حتى **سياق 128K** و**Llama 4 Scout / Mistral Large 123B INT4**.
- **8× RTX 4090 24GB / 4× RTX 4090 48GB (192 GB):** يعادل سعة بطاقة B200 واحدة (**192 GB**) لنماذج **70B FP16** و**123B–141B FP8 128K** و**Qwen3-235B-A22B INT4 128K** (`147.88 GB`).
- **8× RTX 5090 32GB (256 GB) و8× RTX 4090 48GB (384 GB):** يفتح **355B–480B INT4** (`233–284 GB`) و**DeepSeek-R1/V3 671B INT4 128K** (`361.85 GB`، تغطية **99/100** نموذج بدقة INT4).

---

## 3. روابط النشر والحاسبة

- **استئجار RTX 4090 24GB:** [https://cloudgpu.app/ar/rent-rtx-4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **استئجار RTX 4090 48GB:** [https://cloudgpu.app/ar/rent-rtx-4090-48gb](https://cloudgpu.app/ar/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **استئجار RTX 5090 32GB:** [https://cloudgpu.app/ar/rent-rtx-5090](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **حاسبة GPU VRAM التفاعلية (6 لغات):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور الحذف):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توافر البطاقات المباشر:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تتم صيانته بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
